import os
import time
from playwright.sync_api import sync_playwright

APP_URL = os.getenv(
    "STREAMLIT_APP_URL",
    "https://cogniflow-ai-agentic-rag-system-ctkyfqwk4ypwzt8a9tymfz.streamlit.app/",
)


def ping_streamlit_app():
    print(f"🚀 Launching headless browser to ping: {APP_URL}")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        try:
            page.goto(APP_URL, timeout=60000, wait_until="domcontentloaded")
            time.sleep(8)

            wake_button = page.locator("button:has-text('Yes, get this app back up!')")
            if wake_button.count() > 0:
                print("⚡ App was asleep. Clicking Wake Up button...")
                wake_button.first.click()
                print("Waiting 45s for cold start / embeddings / ChromaDB...")
                time.sleep(45)

            expander = page.locator("summary").first
            if expander.count() > 0:
                expander.click()
                print("Interacted with expander element!")
                time.sleep(2)
            else:
                page.mouse.click(200, 200)
                print(" Sent page interaction for active session!")
                time.sleep(2)

            print("CogniRAG-AI Keep-Alive Ping Successful!")

        except Exception as e:
            print(f"❌ Error pinging Streamlit app: {str(e)}")

        finally:
            browser.close()


if __name__ == "__main__":
    ping_streamlit_app()