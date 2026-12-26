# The LeanGrad website: the book and every source file, built
# from this repository by site/build.py, then served as static files by
# busybox httpd on port 8080, as an unprivileged user (it serves x.gz for x
# when the browser takes gzip: run.py writes them for Pyodide). The mansus.org k3s
# cluster runs it: see .k3s/values.yaml, .github/workflows/deploy.yml and
# site/README.md.

# Stage 1: build the site, with the versions pinned in python/uv.lock
# (Astral's official uv image, pinned to the uv this lock was made with).
FROM ghcr.io/astral-sh/uv:0.11.21-python3.13-trixie-slim AS build
WORKDIR /src
# Pango and HarfBuzz set the PDF's text, through WeasyPrint.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libpango-1.0-0 libpangoft2-1.0-0 libharfbuzz-subset0 \
 && rm -rf /var/lib/apt/lists/*
COPY . .
RUN cd python && uv run --frozen --only-group site python ../site/build.py

# Stage 2: serve the result.
FROM busybox:stable
RUN adduser -D -u 10001 app \
 && printf 'E404:/www/404.html\n.css:text/css\n.js:text/javascript\n.mjs:text/javascript\n.json:application/json\n.wasm:application/wasm\n.zip:application/zip\n.whl:application/zip\n.txt:text/plain\n.svg:image/svg+xml\n.pdf:application/pdf\n.epub:application/epub+zip\n' > /etc/httpd.conf
COPY --from=build /src/site/public /www
USER 10001
EXPOSE 8080
CMD ["httpd", "-f", "-p", "8080", "-h", "/www", "-c", "/etc/httpd.conf"]
