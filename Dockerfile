# The LeanGrad website: the book, the course, and every source file, built
# from this repository by site/build.py, then served as static files by
# busybox httpd on port 8080, as an unprivileged user. The mansus.org k3s
# cluster runs it: see .k3s/values.yaml, .github/workflows/deploy.yml and
# site/README.md.

# Stage 1: build the site, with the versions pinned in python/uv.lock
# (Astral's official uv image, pinned to the uv this lock was made with).
FROM ghcr.io/astral-sh/uv:0.11.21-python3.13-trixie-slim AS build
WORKDIR /src
COPY . .
RUN cd python && uv run --frozen --only-group site python ../site/build.py

# Stage 2: serve the result.
FROM busybox:stable
RUN adduser -D -u 10001 app \
 && printf 'E404:/www/404.html\n.css:text/css\n.js:text/javascript\n.svg:image/svg+xml\n' > /etc/httpd.conf
COPY --from=build /src/site/public /www
USER 10001
EXPOSE 8080
CMD ["httpd", "-f", "-p", "8080", "-h", "/www", "-c", "/etc/httpd.conf"]
