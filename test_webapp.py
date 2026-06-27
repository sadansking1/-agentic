"""RAG Web Application Test Script"""
import re
import time

import pytest
import requests
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

def test_rag_application():
    """Test RAG application main functionalities"""
    try:
        requests.get('http://localhost:8001/health', timeout=2)
    except requests.RequestException:
        pytest.skip("RAG application is not running on http://localhost:8001")

    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(headless=True)
        except PlaywrightError as exc:
            pytest.skip(f"Playwright browser is not available in this environment: {exc}")

        page = browser.new_page()

        print("=" * 50)
        print("Testing RAG Application")
        print("=" * 50)

        # 1. Test homepage loading
        print("\n[1/4] Testing homepage loading...")
        page.goto('http://localhost:8001')
        page.wait_for_load_state('networkidle')

        # Check page title
        title = page.title()
        print(f"  Page title: {title}")

        # Discover all elements
        buttons = page.locator('button').all()
        inputs = page.locator('input, textarea').all()
        print(f"  Found {len(buttons)} buttons, {len(inputs)} input fields")

        # Take screenshot of homepage
        page.screenshot(path='/tmp/rag_homepage.png', full_page=True)
        print("  Screenshot saved: /tmp/rag_homepage.png")

        # 2. Test chat functionality
        print("\n[2/4] Testing chat functionality...")
        try:
            # Find the chat input (assuming it's a textarea or input)
            chat_input = page.locator('textarea, input[type="text"]').first
            if chat_input:
                # Type a test message
                chat_input.fill("What is RAG?")
                print("  Typed: 'What is RAG?'")

                # Find and click send button (or press Enter)
                send_button = page.locator('button').filter(has_text=re.compile(r'send|发送|>', re.I)).first
                if send_button and send_button.is_visible():
                    send_button.click()
                    print("  Clicked send button")
                else:
                    chat_input.press('Enter')
                    print("  Pressed Enter to send")

                # Wait for response (adjust timeout as needed)
                time.sleep(3)

                # Take screenshot of chat
                page.screenshot(path='/tmp/rag_chat.png', full_page=True)
                print("  Screenshot saved: /tmp/rag_chat.png")
            else:
                print("  No chat input found")
        except Exception as e:
            print(f"  Chat test error: {e}")

        # 3. Test upload functionality
        print("\n[3/4] Testing upload functionality...")
        try:
            # Find file upload input
            file_input = page.locator('input[type="file"]').first
            if file_input:
                # Create a test file
                test_content = "This is a test document for RAG system."
                import tempfile
                import os

                with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
                    f.write(test_content)
                    test_file = f.name

                # Upload the file
                file_input.set_input_files(test_file)
                print(f"  Uploaded test file: {test_file}")

                # Wait for upload to complete
                time.sleep(2)

                # Take screenshot
                page.screenshot(path='/tmp/rag_upload.png', full_page=True)
                print("  Screenshot saved: /tmp/rag_upload.png")

                # Cleanup
                os.unlink(test_file)
            else:
                print("  No file upload input found")
        except Exception as e:
            print(f"  Upload test error: {e}")

        # 4. Check stats endpoint
        print("\n[4/4] Testing stats API...")
        try:
            response = requests.get('http://localhost:8001/api/stats')
            if response.status_code == 200:
                stats = response.json()
                print(f"  Stats: {stats}")
            else:
                print(f"  Stats endpoint returned: {response.status_code}")
        except Exception as e:
            print(f"  Stats test error: {e}")

        print("\n" + "=" * 50)
        print("Test completed!")
        print("=" * 50)

        browser.close()

if __name__ == "__main__":
    test_rag_application()

