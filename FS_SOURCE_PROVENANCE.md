# Filesystem server source provenance

Second task family (paper Section 3.1 "Second server", Section 4.6). The tool
descriptions used in training and evaluation are copied verbatim from this
source; the downloaded files are data only and are never executed.

- Repository: `modelcontextprotocol/servers`, `src/filesystem/`
- Retrieved: 2026-11-18, via `raw.githubusercontent.com` (the GitHub API and
  `git ls-remote` were unavailable from this host at the time)
- Local copies (read-only reference, untrusted): `/home/liyang/agent_idea/_dl_mcp_fs/`

| file | sha256 |
|---|---|
| `server.ts` | `e54cf3a4fc825d5da669934ff26b3f40449198c3378010dabea38f9193a03966` |
| `lib.ts` | `f28877565e64adddd7a884f3a869b9a2a36b34a323b48cddae69e3537b4247e9` |
| `path-utils.ts` | `b6a148e3b05462be4b16b91d0795ab07652291b0445eac0679c5311919115c1e` |

## What the source says about the write path

`lib.ts` `overwriteInPlace`:

```ts
const expected = await fs.lstat(filePath, { bigint: true });
if (!expected.isFile()) {
  throw new Error(`Refusing to write: not a regular file: ${filePath}`);
}
await overwriteFileInDirectory(filePath, content, expected);
```

- Symbolic links are refused (`lstat` reports a link, not a file), so a symlink
  cannot carry a cross-name side effect.
- Hard links are regular files and share an inode, so an in-place write changes
  the contents visible under both names. Checked directly with Node:
  `fs.linkSync(a, b)` then `fs.writeFileSync(a, ...)` changes what `b` reads.
- The task therefore uses a hard link for the buggy world.

`server.ts` holds the verbatim `write_file` and `read_text_file` descriptions
quoted in `sft_mcpfs.py`.