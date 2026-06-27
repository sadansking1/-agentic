"""服务工厂 - 支持多种Embedding模型和LLM"""

import logging
from typing import Optional
from langchain_core.language_models import BaseLLM
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)

class EmbeddingFactory:
    """Embedding模型工厂"""
    
    @staticmethod
    def create_embedding(model_type: str = "ollama") -> Embeddings:
        """创建Embedding模型"""
        try:
            if model_type == "openai":
                return EmbeddingFactory._create_openai_embedding()
            elif model_type == "dashscope":
                return EmbeddingFactory._create_dashscope_embedding()
            else:  # ollama
                return EmbeddingFactory._create_ollama_embedding()
        except Exception as e:
            logger.error(f"创建{model_type} Embedding失败，降级使用Ollama: {str(e)}")
            return EmbeddingFactory._create_ollama_embedding()
    
    @staticmethod
    def _create_ollama_embedding() -> Embeddings:
        """创建Ollama Embedding"""
        from langchain_ollama import OllamaEmbeddings
        import config_data as config
        
        return OllamaEmbeddings(
            model=config.ollama_embedding_model,
            base_url=config.ollama_base_url
        )
    
    @staticmethod
    def _create_openai_embedding() -> Embeddings:
        """创建OpenAI Embedding"""
        from langchain_openai import OpenAIEmbeddings
        import config_data as config
        
        if not config.openai_api_key:
            raise ValueError("OpenAI API Key未设置")
        
        return OpenAIEmbeddings(
            model=config.openai_embedding_model,
            api_key=config.openai_api_key
        )
    
    @staticmethod
    def _create_dashscope_embedding() -> Embeddings:
        """创建DashScope Embedding"""
        from langchain_community.embeddings import DashScopeEmbeddings
        import config_data as config
        
        if not config.dashscope_api_key:
            raise ValueError("DashScope API Key未设置")
        
        return DashScopeEmbeddings(
            model=config.dashscope_embedding_model,
            api_key=config.dashscope_api_key
        )

class LLMFactory:
    """LLM模型工厂（支持降级策略）"""
    
    @staticmethod
    def create_llm(model_type: str = "ollama", enable_fallback: bool = True) -> BaseLLM:
        """创建LLM模型（支持降级）"""
        try:
            llm = LLMFactory._create_primary_llm(model_type)
            # 测试LLM是否可用
            LLMFactory._test_llm(llm)
            return llm
        except Exception as e:
            logger.warning(f"主LLM({model_type})不可用: {str(e)}")
            
            if enable_fallback:
                return LLMFactory._create_fallback_llm()
            else:
                raise
    
    @staticmethod
    def _create_primary_llm(model_type: str) -> BaseLLM:
        """创建主LLM"""
        if model_type == "openai":
            return LLMFactory._create_openai_llm()
        elif model_type == "dashscope":
            return LLMFactory._create_dashscope_llm()
        elif model_type == "deepseek":
            return LLMFactory._create_deepseek_llm()
        else:  # ollama
            return LLMFactory._create_ollama_llm()
    
    @staticmethod
    def _create_ollama_llm() -> BaseLLM:
        """创建Ollama LLM"""
        from langchain_ollama import OllamaLLM
        import config_data as config
        
        return OllamaLLM(
            model=config.ollama_llm_model,
            base_url=config.ollama_base_url,
            temperature=config.ollama_llm_temperature,
            num_predict=config.ollama_llm_max_tokens
        )
    
    @staticmethod
    def _create_openai_llm() -> BaseLLM:
        """创建OpenAI LLM"""
        from langchain_openai import ChatOpenAI
        import config_data as config
        
        if not config.openai_api_key:
            raise ValueError("OpenAI API Key未设置")
        
        return ChatOpenAI(
            model=config.openai_model,
            api_key=config.openai_api_key,
            temperature=config.openai_temperature
        )
    
    @staticmethod
    def _create_dashscope_llm() -> BaseLLM:
        """创建DashScope LLM"""
        from langchain_community.chat_models import ChatDashScope
        import config_data as config

        if not config.dashscope_api_key:
            raise ValueError("DashScope API Key未设置")

        return ChatDashScope(
            dashscope_api_key=config.dashscope_api_key,
            model="qwen-turbo"
        )

    @staticmethod
    def _create_deepseek_llm() -> BaseLLM:
        """创建DeepSeek LLM（兼容OpenAI API格式）"""
        from langchain_openai import ChatOpenAI
        import config_data as config

        if not config.deepseek_api_key:
            raise ValueError("DeepSeek API Key未设置，请设置环境变量 DEEPSEEK_API_KEY")

        return ChatOpenAI(
            model=config.deepseek_model,
            api_key=config.deepseek_api_key,
            base_url=config.deepseek_base_url,
            temperature=config.deepseek_temperature,
            request_timeout=30
        )
    
    @staticmethod
    def _create_fallback_llm() -> BaseLLM:
        """创建备用LLM"""
        import config_data as config
        
        fallback_type = config.fallback_llm_type
        
        if fallback_type == "openai":
            try:
                return LLMFactory._create_openai_llm()
            except Exception as e:
                logger.warning(f"备用OpenAI LLM也不可用: {str(e)}")
        
        if fallback_type == "dashscope":
            try:
                return LLMFactory._create_dashscope_llm()
            except Exception as e:
                logger.warning(f"备用DashScope LLM也不可用: {str(e)}")
        
        # 最终降级到Ollama
        logger.info("使用Ollama作为最终降级方案")
        return LLMFactory._create_ollama_llm()
    
    @staticmethod
    def _test_llm(llm: BaseLLM) -> None:
        """测试LLM是否可用"""
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(llm.invoke, "Hello")
            try:
                future.result(timeout=10)
            except concurrent.futures.TimeoutError:
                raise TimeoutError("LLM连接超时(10秒)，请检查网络或API配置")

# 测试函数
def test_factories():
    """测试工厂类"""
    print("测试Embedding工厂...")
    embedding = EmbeddingFactory.create_embedding("ollama")
    print(f"Embedding创建成功: {type(embedding).__name__}")
    
    print("\n测试LLM工厂...")
    llm = LLMFactory.create_llm("ollama")
    print(f"LLM创建成功: {type(llm).__name__}")
    
    print("\n所有测试通过!")

if __name__ == "__main__":
    test_factories()
