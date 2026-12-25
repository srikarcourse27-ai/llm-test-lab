import re
from playwright.sync_api import Page, expect

BASE_URL = "http://127.0.0.1:8000"
AI_TIMEOUT = 90_000  # AI answers can be slow on a laptop (90 seconds)


# Helper: type a question and submit it (by clicking or pressing Enter)
def ask(page, question, use_enter=False):
    page.get_by_test_id("question-input").fill(question)
    if use_enter:
        page.get_by_test_id("question-input").press("Enter")
    else:
        page.get_by_test_id("ask-button").click()


# Helper: wait until the page says the answer has arrived
def wait_for_answer(page):
    expect(page.get_by_test_id("answer")).to_have_attribute(
        "data-state", "done", timeout=AI_TIMEOUT
    )


# 1. SMOKE TEST: the page opens and the main parts are there
def test_page_loads(page: Page):
    page.goto(BASE_URL)
    expect(page).to_have_title("ShopEasy Support")
    heading = page.get_by_role("heading", name="ShopEasy Support")
    expect(heading).to_be_visible()
    expect(page.get_by_test_id("question-input")).to_be_visible()
    expect(page.get_by_test_id("ask-button")).to_be_enabled()


# 2. Clicking Ask shows the right answer AND the right source document
def test_click_ask_shows_answer_and_source(page: Page):
    page.goto(BASE_URL)
    ask(page, "Do gift cards expire?")
    wait_for_answer(page)
    expect(page.get_by_test_id("answer")).to_contain_text(
        re.compile(r"never expire|not expire|n.t expire", re.IGNORECASE)
    )
    expect(page.get_by_test_id("sources")).to_contain_text("payments.txt")


# 3. Pressing Enter works the same as clicking Ask
def test_enter_key_submits(page: Page):
    page.goto(BASE_URL)
    ask(page, "Do you ship to Canada?", use_enter=True)
    wait_for_answer(page)
    expect(page.get_by_test_id("answer")).to_contain_text(
        re.compile(r"united states|within the us|international",
                   re.IGNORECASE)
    )


# 4. NEGATIVE TEST: an empty question shows a helpful message
def test_empty_question_shows_message(page: Page):
    page.goto(BASE_URL)
    ask(page, "")
    expect(page.get_by_test_id("answer")).to_have_text(
        "Please type a question."
    )
    expect(page.get_by_test_id("sources")).to_have_text("")


# 5. REGRESSION TEST for the stale sources bug:
#    a real answer first, THEN an empty question must clear the old sources
def test_empty_question_clears_old_sources(page: Page):
    page.goto(BASE_URL)
    ask(page, "Do gift cards expire?")
    wait_for_answer(page)
    expect(page.get_by_test_id("sources")).to_contain_text("payments.txt")

    ask(page, "")
    expect(page.get_by_test_id("answer")).to_have_text(
        "Please type a question."
    )
    expect(page.get_by_test_id("sources")).to_have_text("")


# 6. The Ask button is disabled while the AI is thinking (no double clicks)
def test_button_disabled_while_loading(page: Page):
    page.goto(BASE_URL)
    ask(page, "How much is express shipping?")
    expect(page.get_by_test_id("ask-button")).to_be_disabled()
    wait_for_answer(page)
    expect(page.get_by_test_id("ask-button")).to_be_enabled()


# 7. API TEST: the backend rejects bad input with status 400
def test_api_rejects_bad_questions(page: Page):
    url = BASE_URL + "/api/ask"

    empty = page.request.post(url, data={"question": "   "})
    assert empty.status == 400

    too_long = page.request.post(url, data={"question": "a" * 501})
    assert too_long.status == 400