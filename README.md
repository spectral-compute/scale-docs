# SCALE documentation

This repository contains the source code for the [SCALE](https://scale-lang.com) 
documentation and examples.

The documentation can be viewed at https://docs.scale-lang.com/.

The root of the documentation files is at [`docs/README.md`](docs/README.md).

Pull requests are welcomed!

The `master` branch holds the current version of the stable documentation.
`unstable` contains the current unstable documentation.

The [`mike`](https://github.com/jimporter/mike) tool is used for managing
documentation versions.

## Compiling the manual

Use uv for installing dependencies:

```sh
uv sync
```

To launch the devserver and see changes live:

```sh
uv run mkdocs serve
```

The API coverage pages (`docs/manual/library/apidiff/`) are generated at build
time from `apidiff/apidiff_out` in the enclosing SCALE source tree, so the
manual must be built from the SCALE checkout matching the release being
documented. Built standalone, those pages are omitted with a warning.

## Publishing

### To publish a new version of the manual for a stable release:

*Make sure not to prepend 'v' to the version number*

- Ensure your changes are all in master, and master is checked out.
- Check out the release tag in the SCALE repo that contains this one: the API coverage and maths precision pages are
  generated from its source tree.
- Create (or update) the appropriate git-tag so we can find the version published later: `git tag <SCALE VERSION NUMBER> && git push origin <SCALE VERSION NUMBER>`
- `uv run mike deploy --push --update-aliases <SCALE VERSION NUMBER> stable`

To deploy an unstable release of the manual:

- Check out the `unstable` branch.
- `uv run mike deploy --push unstable`

### To publish a new version of the manual for an unstable release:

*Make sure not to prepend 'v' to the version number*

- Ensure your changes are all in `unstable`, and `unstable` is checked out.
- `uv run mike deploy --push unstable`

## llms.txt

[`docs/llms.txt`](docs/llms.txt) is an index of the manual for LLMs, in the [llms.txt](https://llmstxt.org) format.
It is written by hand: update it when you add, move or remove a page. Its links point to `/stable/`.

It is published in two places:

- `/<version>/llms.txt` and `/stable/llms.txt`: `mike deploy` copies the file along with the rest of the manual.
- `/llms.txt`, at the root of the site: `mike` doesn't touch this copy, so update it after publishing a stable release:

```sh
git fetch origin gh-pages
git worktree add --detach ../scale-docs-pages origin/gh-pages
cp docs/llms.txt ../scale-docs-pages/llms.txt
git -C ../scale-docs-pages commit -m "Update the root llms.txt" llms.txt
git -C ../scale-docs-pages push origin HEAD:gh-pages
git worktree remove ../scale-docs-pages
```

`_redirects`, `robots.txt` and `404.html` are also at the root of `gh-pages`, and are edited there.
