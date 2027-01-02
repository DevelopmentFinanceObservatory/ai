# Vendored view files

presentation-mcp serves these files to a view's iframe from its own origin (`presentation_mcp.views.assets`), so the renderer resource's CSP names that origin alone. The routes serve only names found here, with `Cache-Control: public, max-age=31536000, immutable`, so a file's content never changes under its name.

## Prefab renderer

`prefab-ui/app/` holds every `.js` and `.css` file of `dist/app/` from the npm package `@prefecthq/prefab-ui` 0.21.1, the version of the `prefab-ui` Python package that `services/presentation-mcp/pyproject.toml` pins. `dist/app/index.html` is left out; the renderer page is built in `presentation_mcp.views.theme`. `prefab-ui/package.json` is the npm package's own and names the version; `prefab-ui/LICENSE` is Prefab's Apache 2.0 licence from the Python wheel.

| File                             | sha256                                                             |
| -------------------------------- | ------------------------------------------------------------------ |
| `prefecthq-prefab-ui-0.21.1.tgz` | `8de1ac5e30048d62f5304c3beeb318a466802e38b52e52ee4778ed9fd2441d55` |
| `app/renderer.js`                | `3b11105d87075a0bdb9d0e668c079dd3c0ba205b9335a898c009bddca36c1f90` |
| `app/renderer.css`               | `7b6054a397f068da2637eb4971c30a813f4ec784e763fc6a3672d9a4df286cf4` |

After a `prefab-ui` version bump, `test_the_vendored_renderer_is_the_installed_prefab_version` fails until the files are replaced. To replace them, with `PKG` the absolute path of `services/presentation-mcp/src/presentation_mcp`, in an empty scratch directory:

```sh
npm pack @prefecthq/prefab-ui@<version>
tar xzf prefecthq-prefab-ui-<version>.tgz
rm -r $PKG/views/vendor/prefab-ui/app
mkdir $PKG/views/vendor/prefab-ui/app
cp package/dist/app/*.js package/dist/app/*.css $PKG/views/vendor/prefab-ui/app/
cp package/package.json $PKG/views/vendor/prefab-ui/package.json
```

Check the tarball's sha1 against `npm view @prefecthq/prefab-ui@<version> dist.shasum` first, and update the table above. The served path carries the version (`/prefab-<version>/`) and only the vendored version is served, so a renderer page a host cached before the bump draws nothing until the host reads the page again. The site proxy (`developmentfinance.org/mcp/presentation/...`) forwards `prefab-<version>/<name>` for names of dot-separated parts of letters, digits, `_` and `-`, each part non-empty, ending in `.js` or `.css`, such as `purify.es-B0GVEFWD.js`.

## Fonts

`fonts/` holds the woff2 files `THEME_CSS` names in its `@font-face` rules, from Fontsource's npm packages, each split into Latin and Latin Extended:

| Files                                                                                                 | Package                             | sha1 of the tarball                        |
| ----------------------------------------------------------------------------------------------------- | ----------------------------------- | ------------------------------------------ |
| `outfit-latin-wght-normal.woff2`, `outfit-latin-ext-wght-normal.woff2` (variable, weights 100 to 900) | `@fontsource-variable/outfit` 5.3.1 | `d93a76f6d2bb5b3e3bd3ace7e5b7a27969ae3eb1` |
| `dm-mono-latin-{400,500}-normal.woff2`, `dm-mono-latin-ext-{400,500}-normal.woff2`                    | `@fontsource/dm-mono` 5.3.1         | `f830f1c101431c5afd94e176bcda0f3d8ddfe632` |

Both fonts are under the SIL Open Font License 1.1: `OFL-Outfit.txt` and `OFL-DM-Mono.txt` are the packages' `LICENSE` files. Copy a replacement from the package's `files/` directory. A font whose content changes takes a new file name, since a browser keeps the old one for a year. The site proxy forwards `fonts/<name>.woff2` for names of lowercase letters, digits and `-`.
