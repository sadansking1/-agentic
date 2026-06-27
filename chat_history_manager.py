"""对话历史管理器 - 支持历史对话总结"""

import json
import os
import logging
import re
import threading
from typing import List, Dict, Optional
from datetime import datetime

logger = logging.getLogger(__name__)


class ChatHistoryManager:
    """对话历史管理器"""

    def __init__(self, history_file: str = None, max_messages: int = 10, summary_threshold: int = 5):
        import config_data as config

        self.history_file = history_file or config.history_file
        self.sessions_dir = config.sessions_dir
        self.max_messages = max_messages or config.max_history_messages
        self.summary_threshold = summary_threshold or config.summary_threshold
        self.summary = ""  # 兼容旧调用；真实总结按 session 存储
        self._summaries: Dict[str, str] = {}
        self._lock = threading.RLock()

        # 确保目录存在
        os.makedirs(os.path.dirname(self.history_file), exist_ok=True)
        os.makedirs(self.sessions_dir, exist_ok=True)

    @staticmethod
    def _session_key(session_id: Optional[str] = None) -> str:
        return str(session_id or "default")

    def _get_history_file(self, session_id: Optional[str] = None) -> str:
        if not session_id:
            return self.history_file
        safe_session_id = re.sub(r"[^a-zA-Z0-9_.-]", "_", str(session_id))[:120] or "default"
        return os.path.join(self.sessions_dir, f"{safe_session_id}.json")

    def load_history(self, session_id: Optional[str] = None) -> List[Dict]:
        """加载对话历史"""
        history_file = self._get_history_file(session_id)
        if not os.path.exists(history_file):
            return []

        with self._lock:
            try:
                with open(history_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    # 加载总结（如果存在）
                    if isinstance(data, dict):
                        summary = data.get("summary", "")
                        self._summaries[self._session_key(session_id)] = summary
                        self.summary = summary
                        return data.get("messages", [])
                    return data
            except Exception as e:
                logger.error(f"加载历史失败: {str(e)}")
                return []

    def save_history(self, messages: List[Dict], session_id: Optional[str] = None):
        """保存对话历史"""
        with self._lock:
            try:
                history_file = self._get_history_file(session_id)
                os.makedirs(os.path.dirname(history_file), exist_ok=True)
                summary = self._summaries.get(self._session_key(session_id), self.summary)
                data = {
                    "messages": messages,
                    "summary": summary,
                    "session_id": session_id or "default",
                    "updated_at": datetime.now().isoformat()
                }
                with open(history_file, 'w', encoding='utf-8') as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
            except Exception as e:
                logger.error(f"保存历史失败: {str(e)}")

    def add_message(self, role: str, content: str, session_id: Optional[str] = None) -> List[Dict]:
        """添加消息并返回更新后的历史"""
        with self._lock:
            messages = self.load_history(session_id)
            messages.append({
                "role": role,
                "content": content,
                "timestamp": datetime.now().isoformat()
            })

            # 保持最大消息数限制
            if len(messages) > self.max_messages:
                # 移除最早的消息（保留系统总结）
                messages = messages[-self.max_messages:]

            self.save_history(messages, session_id)
            return messages

    def clear_history(self, session_id: Optional[str] = None):
        """清空对话历史"""
        with self._lock:
            key = self._session_key(session_id)
            self._summaries.pop(key, None)
            self.summary = ""
            history_file = self._get_history_file(session_id)
            if os.path.exists(history_file):
                os.remove(history_file)
            logger.info("对话历史已清空")

    def get_history_for_prompt(self, session_id: Optional[str] = None) -> str:
        """获取用于提示词的历史对话（格式化）"""
        messages = self.load_history(session_id)
        summary = self._summaries.get(self._session_key(session_id), "")

        if not messages and not summary:
            return "无历史对话"

        result = []

        # 如果有总结，先添加总结
        if summary:
            result.append(f"【历史对话总结】\n{summary}")

        # 添加最近的几轮对话
        if messages:
            result.append("【最近对话】")
            for msg in messages[-self.summary_threshold:]:
                role = "用户" if msg["role"] == "user" else "助手"
                result.append(f"{role}: {msg['content']}")

        return "\n".join(result)

    def should_summarize(self, session_id: Optional[str] = None) -> bool:
        """判断是否需要总结"""
        messages = self.load_history(session_id)
        # 当消息数达到阈值时触发总结
        return len(messages) >= self.summary_threshold

    def summarize_history(self, llm, session_id: Optional[str] = None) -> str:
        """使用 LLM 总结历史对话"""
        messages = self.load_history(session_id)

        if len(messages) < 3:
            return ""

        # 构建需要总结的文本
        conversation_text = []
        for msg in messages[:-2]:  # 保留最近2条不总结
            role = "用户" if msg["role"] == "user" else "助手"
            conversation_text.append(f"{role}: {msg['content']}")

        if not conversation_text:
            return ""

        prompt = f"""请对以下对话历史进行简要总结，提取关键信息点，用于后续对话的上下文理解。
总结要简洁明了，突出重点：

{chr(10).join(conversation_text)}

        请用一段话总结上述对话的关键内容："""

        try:
            response = llm.invoke(prompt)
            summary = str(getattr(response, "content", response)).strip()
            key = self._session_key(session_id)
            self._summaries[key] = summary
            self.summary = summary

            # 保留最近2条消息，清空旧的
            recent_messages = messages[-2:]
            self.save_history(recent_messages, session_id)

            logger.info(f"历史对话已总结: {summary[:50]}...")
            return summary
        except Exception as e:
            logger.error(f"总结历史失败: {str(e)}")
            return ""

    def get_stats(self, session_id: Optional[str] = None) -> Dict:
        """获取历史统计信息"""
        messages = self.load_history(session_id)
        summary = self._summaries.get(self._session_key(session_id), "")
        session_count = 0
        if os.path.exists(self.sessions_dir):
            session_count = len([name for name in os.listdir(self.sessions_dir) if name.endswith(".json")])
        return {
            "total_messages": len(messages),
            "has_summary": bool(summary),
            "summary_length": len(summary) if summary else 0,
            "session_count": session_count
        }


# 测试函数
def test_history_manager():
    """测试历史管理器"""
    print("测试对话历史管理器...")

    manager = ChatHistoryManager("./test_history.json")
    manager.clear_history()

    # 添加测试消息
    manager.add_message("user", "你好")
    manager.add_message("assistant", "你好！有什么可以帮助你的？")
    manager.add_message("user", "介绍一下Python")
    manager.add_message("assistant", "Python是一种高级编程语言...")

    print(f"历史消息数: {len(manager.load_history())}")
    print(f"是否需要总结: {manager.should_summarize()}")

    # 测试提示词格式
    prompt_history = manager.get_history_for_prompt()
    print(f"提示词历史:\n{prompt_history}")

    # 清理
    manager.clear_history()
    os.remove("./test_history.json")

    print("\n测试通过!")


if __name__ == "__main__":
    test_history_manager()
