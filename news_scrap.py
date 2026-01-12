import argparse
import csv
import logging
from typing import Iterable

import requests
from bs4 import BeautifulSoup
from requests import Response
from urllib.parse import urljoin


LOGGER = logging.getLogger(__name__)


def fetch_page(url: str, *, headers: dict | None = None, timeout: int = 10) -> Response:
    """Fetch a URL with basic error handling."""

    try:
        response = requests.get(url, headers=headers, timeout=timeout)
        response.raise_for_status()
        LOGGER.debug("Fetched %s with status %s", url, response.status_code)
        return response
    except requests.RequestException as exc:  # pragma: no cover - network failures
        LOGGER.error("Failed to fetch %s: %s", url, exc)
        raise


def parse_front_page(html: str, base_url: str) -> list[dict[str, object]]:
    """Parse Hacker News front page rows into structured dictionaries."""

    soup = BeautifulSoup(html, "html.parser")
    items = []

    for row in soup.find_all("tr", class_="athing"):
        rank_tag = row.find("span", class_="rank")
        rank_text = rank_tag.text.strip(".") if rank_tag else "0"
        try:
            rank = int(rank_text)
        except ValueError:
            LOGGER.debug("Unexpected rank text '%s'; defaulting to 0", rank_text)
            rank = 0

        title_span = row.find("span", class_="titleline")
        if title_span and title_span.a:
            title = title_span.a.text.strip()
            link = urljoin(base_url, title_span.a.get("href", ""))
        else:
            title = "N/A"
            link = "N/A"

        subtext_row = row.find_next_sibling("tr")
        subtext = subtext_row.find("td", class_="subtext") if subtext_row else None

        votes = 0
        comments_count = 0
        if subtext:
            vote_tag = subtext.find("span", class_="score")
            if vote_tag and vote_tag.text:
                vote_text = vote_tag.text.replace(" points", "").strip()
                try:
                    votes = int(vote_text)
                except ValueError:
                    LOGGER.debug("Unexpected vote text '%s'; defaulting to 0", vote_text)

            comment_links = [a for a in subtext.find_all("a") if "comment" in a.text]
            if comment_links:
                comment_text = comment_links[-1].text.split()[0]
                if comment_text.isdigit():
                    comments_count = int(comment_text)

        items.append(
            {
                "rank": rank,
                "title": title,
                "url": link,
                "votes": votes,
                "comments": comments_count,
            }
        )

    return items


def write_csv(rows: Iterable[dict[str, object]], output_path: str) -> None:
    """Write parsed rows to a CSV file."""

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Rank", "Title", "URL", "Votes", "Comments"])
        for item in rows:
            writer.writerow(
                [item["rank"], item["title"], item["url"], item["votes"], item["comments"]]
            )


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scrape the Hacker News front page.")
    parser.add_argument(
        "--output",
        default="hackernews.csv",
        help="Path to the CSV file that will receive the results.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit the number of items to save/print (0 means no limit).",
    )
    parser.add_argument(
        "--no-print",
        action="store_true",
        help="Disable printing items to stdout.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging for troubleshooting.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)

    url = "https://news.ycombinator.com/"
    headers = {"User-Agent": "Mozilla/5.0"}

    response = fetch_page(url, headers=headers)
    items = parse_front_page(response.text, url)

    limit = args.limit if args.limit and args.limit > 0 else None
    if limit is not None:
        items = items[:limit]

    write_csv(items, args.output)
    LOGGER.info("Wrote %s items to %s", len(items), args.output)

    if not args.no_print:
        for item in items:
            print(
                f"{item['rank']}. {item['title']} | Votes: {item['votes']} | Comments: {item['comments']}"
            )


if __name__ == "__main__":
    main()
