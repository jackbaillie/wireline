"""Convert every rule in rules/ to an Elasticsearch Lucene query."""
import pathlib

from sigma.backends.elasticsearch import LuceneBackend
from sigma.collection import SigmaCollection


def main() -> None:
    rules = SigmaCollection.load_ruleset([pathlib.Path("rules")])
    for query in LuceneBackend().convert(rules):
        print(query)


if __name__ == "__main__":
    main()
