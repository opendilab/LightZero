#!/bin/bash

# Count Python lines across the repository using cloc.
set -eo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SUMMARY="$(cloc "$REPO_ROOT" --include-lang=Python --md | tail -n 1)"

# The $SUMMARY is one line of a markdown table and looks like this:
# SUM:|101|3123|2238|10783
# We use the following command to split it into an array.
IFS='|' read -r -a TOKENS <<<"$SUMMARY"

COMMENT_LINES=${TOKENS[3]}
LINES_OF_CODE=${TOKENS[4]}

# Print all results if no arguments are given.
if [[ $# -eq 0 ]]; then
  awk -v a="$LINES_OF_CODE" \
    'BEGIN {printf "Lines of source code: %6.1fk\n", a/1000}'
  awk -v a="$COMMENT_LINES" \
    'BEGIN {printf "Lines of comments:    %6.1fk\n", a/1000}'
  awk -v a="$COMMENT_LINES" -v b="$LINES_OF_CODE" \
    'BEGIN {printf "Comment Percentage:   %6.1f%%\n", 100*a/b}'
  exit 0
fi

# Show lines of code if --loc is given.
if [[ $* == *--loc* ]]; then
  awk -v a="$LINES_OF_CODE" \
    'BEGIN {printf "%.1fk\n", a/1000}'
fi

# Show lines of comments if --comments is given.
if [[ $* == *--comments* ]]; then
  awk -v a="$COMMENT_LINES" \
    'BEGIN {printf "%.1fk\n", a/1000}'
fi

# Show percentage of comments if --percentage is given.
if [[ $* == *--percentage* ]]; then
  awk -v a="$COMMENT_LINES" -v b="$LINES_OF_CODE" \
    'BEGIN {printf "%.1f\n", 100*a/b}'
fi
