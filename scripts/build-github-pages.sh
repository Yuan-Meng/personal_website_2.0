#!/usr/bin/env bash
#
# Build the site for GitHub Pages.
#
# Usage: scripts/build-github-pages.sh <base-url> <output-dir>
#   e.g. scripts/build-github-pages.sh https://yuan-meng.github.io /tmp/site
#
# Runs the same production build as Netlify (see netlify.toml), with two differences:
#   - the base URL is the address GitHub Pages serves the site from
#   - the output goes to a fresh directory, not the committed public/ folder,
#     so only pages that exist in content/ are published

set -euo pipefail

usage="usage: $0 <base-url> <output-dir>"
base_url="${1:?${usage}}"
out_dir="${2:?${usage}}"

# Exactly one trailing slash.
base_url="${base_url%/}/"

if [[ -e "${out_dir}" && -n "$(ls -A "${out_dir}")" ]]; then
  echo "error: ${out_dir} already exists and is not empty" >&2
  exit 1
fi

HUGO_ENV=production HUGO_ENABLEGITINFO=true \
  hugo --gc --minify --baseURL "${base_url}" --destination "${out_dir}"

# Posts link to each other with absolute https://www.yuan-meng.com/... URLs.
# Point those at this deployment so cross-links work on whichever host serves it.
# Only HTML, XML and JSON are touched: CSS and JS are fingerprinted, and editing
# them would break their integrity hashes.
export BASE_URL="${base_url}"
find "${out_dir}" -type f \( -name '*.html' -o -name '*.xml' -o -name '*.json' \) \
  -exec perl -pi -e 's{https?://(?:www\.)?yuan-meng\.com/}{$ENV{BASE_URL}}g' {} +

echo "Built ${base_url} into ${out_dir}"
