#!/bin/sh
# Pack @drawcall/mesh into $1 and check the tarball: the bundled browser and Node builds, their types, the skill and the
# licence, which pnpm takes from the repository's root, and no dependency on the workspace's internal packages, which
# the builds inline; they stay devDependencies.
set -eu
out="$1"
mkdir -p "$out"
pnpm --filter @drawcall/mesh pack --pack-destination "$out"
tarball=$(ls "$out"/drawcall-mesh-*.tgz)
files=$(tar -tzf "$tarball")
for file in package/dist/index.js package/dist/node.js package/dist/index.d.ts package/skills/mesh/SKILL.md package/README.md package/LICENSE; do
  echo "$files" | grep -qx "$file" || { echo "$tarball lacks $file" >&2; exit 1; }
done
manifest=$(tar -xzOf "$tarball" package/package.json)
installed=$(echo "$manifest" | node -e 'const m = JSON.parse(require("fs").readFileSync(0, "utf8")); console.log(JSON.stringify([m.dependencies, m.peerDependencies, m.optionalDependencies]))')
if echo "$manifest" | grep -q 'workspace:' || echo "$installed" | grep -q '"@drawcall/\(merge\|ao\|bindless\)"'; then
  echo "$tarball depends on the workspace's internal packages:" >&2
  echo "$manifest" >&2
  exit 1
fi
if tar -xzOf "$tarball" --wildcards 'package/dist/*' | grep -qE "[\"']@drawcall/(merge|ao|bindless)[\"'/]"; then
  echo "$tarball imports the workspace's internal packages instead of bundling them" >&2
  exit 1
fi
echo "$tarball: bundled, with no internal dependencies"
