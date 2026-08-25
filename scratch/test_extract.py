from playwright.sync_api import sync_playwright

def test():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
        page.goto("https://www.reddit.com/r/DeveloperJobs/comments/1u2n3zy/looking_for_an_experienced_flutter_developer/")
        page.wait_for_timeout(3000)
        res = page.evaluate("""() => {
            const el = document.querySelector('shreddit-post');
            if (el) {
                const textEl = el.querySelector('[slot="text-body"], div.text-neutral-content, div[id*="post-rtjson"]');
                return {
                    title: el.getAttribute('post-title'),
                    author: el.getAttribute('author'),
                    subreddit: el.getAttribute('subreddit-prefixed-name'),
                    score: el.getAttribute('score'),
                    created: el.getAttribute('created-timestamp'),
                    post_text: textEl ? textEl.innerText : el.innerText
                };
            }
            return null;
        }""")
        print("RESULT:", res)
        browser.close()

if __name__ == "__main__":
    test()
