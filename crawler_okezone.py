import requests
import pandas as pd
from bs4 import BeautifulSoup
from datetime import datetime, timedelta
from tqdm import tqdm
import time

TARGET_PER_CLASS = 150

dataset = []

counter = {
    "sports": 0,
    "celebrity": 0,
    "economy": 0,
    "others": 0
}

visited_urls = set()

headers = {
    "User-Agent": "Mozilla/5.0"
}


def get_label(url):
    url = url.lower()

    if "sports.okezone.com" in url:
        return "sports"

    elif "bola.okezone.com" in url:
        return "sports"

    elif "celebrity.okezone.com" in url:
        return "celebrity"

    elif "economy.okezone.com" in url:
        return "economy"

    else:
        return "others"


def target_reached():
    return all(
        value >= TARGET_PER_CLASS
        for value in counter.values()
    )


def get_article(url):

    try:
        response = requests.get(
            url,
            headers=headers,
            timeout=15
        )

        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        title_tag = soup.select_one(
            "div.title-article h1"
        )

        content_div = soup.select_one(
            "div.c-detail.read"
        )

        if not title_tag or not content_div:
            return None

        paragraphs = content_div.find_all("p")

        content = " ".join(
            p.get_text(" ", strip=True)
            for p in paragraphs
        )

        if len(content.strip()) < 100:
            return None

        return {
            "title": title_tag.get_text(strip=True),
            "content": content
        }

    except Exception:
        return None


start_date = datetime(
    2026,
    6,
    13
)

days_checked = 0
max_days = 365

while not target_reached() and days_checked < max_days:

    current_date = start_date - timedelta(
        days=days_checked
    )

    payload = {
        "tgl": current_date.strftime("%d"),
        "bln": current_date.strftime("%m"),
        "thn": current_date.strftime("%Y")
    }

    try:

        response = requests.post(
            "https://index.okezone.com/bydate/index",
            data=payload,
            headers=headers,
            timeout=20
        )

        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        links = soup.select(
            "li.idx-list h4 a"
        )

        print(
            f"Tanggal {current_date.strftime('%d-%m-%Y')} | "
            f"{len(links)} artikel"
        )

        for item in tqdm(
            links,
            leave=False
        ):

            url = item["href"]

            if url in visited_urls:
                continue

            visited_urls.add(url)

            label = get_label(url)

            if counter[label] >= TARGET_PER_CLASS:
                continue

            article = get_article(url)

            if article is None:
                continue

            dataset.append({
                "title": article["title"],
                "content": article["content"],
                "label": label,
                "url": url
            })

            counter[label] += 1

            print(counter)

            if target_reached():
                break

            time.sleep(0.5)

    except Exception as e:
        print("Error:", e)

    days_checked += 1

print("\nSELESAI")
print(counter)

df = pd.DataFrame(dataset)

df.to_csv(
    "okezone_news.csv",
    index=False,
    encoding="utf-8-sig"
)

df.drop_duplicates(subset=['url'], inplace=True)
print(
    f"Dataset tersimpan: {len(df)} artikel"
)