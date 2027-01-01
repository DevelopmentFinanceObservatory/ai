# Vendored view files

presentation-mcp serves these files to a view's iframe from its public address (`views/assets.py`). Browsers keep each for a year, so a file's content never changes under its name.

## Prefab renderer

`prefab-ui/app/` has every `.js` and `.css` file of `dist/app/` from the npm package `@prefecthq/prefab-ui`, at the version of the `prefab-ui` Python package that `services/presentation-mcp/pyproject.toml` pins. `prefab-ui/LICENSE` is Prefab's Apache 2.0 licence, from the Python wheel.

| File                             | sha256                                                             |
| -------------------------------- | ------------------------------------------------------------------ |
| `prefecthq-prefab-ui-0.21.1.tgz` | `8de1ac5e30048d62f5304c3beeb318a466802e38b52e52ee4778ed9fd2441d55` |
| `app/renderer.js`                | `3b11105d87075a0bdb9d0e668c079dd3c0ba205b9335a898c009bddca36c1f90` |
| `app/renderer.css`               | `7b6054a397f068da2637eb4971c30a813f4ec784e763fc6a3672d9a4df286cf4` |

After a version bump, `test_the_vendored_renderer_is_the_installed_prefab_version` fails until the files are replaced. Run these in an empty scratch directory, with `PKG` the absolute path of `services/presentation-mcp/src/presentation_mcp`. Before unpacking, check the tarball's sha1 against `npm view @prefecthq/prefab-ui@<version> dist.shasum`.

```sh
npm pack @prefecthq/prefab-ui@<version>
tar xzf prefecthq-prefab-ui-<version>.tgz
rm -r $PKG/views/vendor/prefab-ui/app
mkdir $PKG/views/vendor/prefab-ui/app
cp package/dist/app/*.js package/dist/app/*.css $PKG/views/vendor/prefab-ui/app/
cp package/package.json $PKG/views/vendor/prefab-ui/package.json
```

Then update the table above. Only the vendored version is served, so a renderer page a host cached before the bump draws nothing until the host reads the page again.

The website's proxy forwards `prefab-<version>/<name>` only for names of letters, digits, `_` and `-` in non-empty parts joined by dots, ending in `.js` or `.css`, such as `purify.es-B0GVEFWD.js` (`src/lib/proxy/mcpAssets.ts` there). A version has to be three numbers. Change the proxy first if a new file does not fit.

## Fonts

`fonts/` has the woff2 files the theme names, from Fontsource's npm packages:

| Files                                                                                                 | Package                             | sha1 of the tarball                        |
| ----------------------------------------------------------------------------------------------------- | ----------------------------------- | ------------------------------------------ |
| `outfit-latin-wght-normal.woff2`, `outfit-latin-ext-wght-normal.woff2` (variable, weights 100 to 900) | `@fontsource-variable/outfit` 5.3.1 | `d93a76f6d2bb5b3e3bd3ace7e5b7a27969ae3eb1` |
| `dm-mono-latin-{400,500}-normal.woff2`, `dm-mono-latin-ext-{400,500}-normal.woff2`                    | `@fontsource/dm-mono` 5.3.1         | `f830f1c101431c5afd94e176bcda0f3d8ddfe632` |

Both are under the SIL Open Font License 1.1, and the `OFL-*.txt` files are the packages' `LICENSE` files. Copy a replacement from the package's `files/` directory and give changed content a new file name. The website's proxy forwards font names of lowercase letters, digits and `-`.
