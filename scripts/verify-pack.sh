#!/bin/sh
# Pack @drawcall/mesh into $1, or a temporary directory, from a staging directory, whose manifest leaves out what only
# the workspace uses: its scripts and devDependencies, among them the internal packages the builds inline, and its
# entries, which name the sources the workspace runs, replaced by the builds publishConfig names. Then check the
# tarball: the bundled builds, their types, the skill, the readme and the licence, and nothing that names the internal
# packages or the sources.
set -eu
out="${1:-$(mktemp -d)}"
mkdir -p "$out"
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
cp -r packages/mesh/dist packages/mesh/skills packages/mesh/README.md LICENSE "$stage"
node -e '
  const manifest = JSON.parse(require("fs").readFileSync("packages/mesh/package.json", "utf8"));
  delete manifest.scripts;
  delete manifest.devDependencies;
  const { access, ...entries } = manifest.publishConfig;
  Object.assign(manifest, entries);
  manifest.publishConfig = { access };
  process.stdout.write(JSON.stringify(manifest, null, 2) + "\n");
' > "$stage/package.json"
(cd "$stage" && npm pack --silent --pack-destination "$out" > /dev/null)
tarball=$(ls "$out"/drawcall-mesh-*.tgz)
files=$(tar -tzf "$tarball")
for file in package/dist/index.js package/dist/node.js package/dist/index.d.ts package/skills/mesh/SKILL.md package/README.md package/LICENSE; do
  echo "$files" | grep -qx "$file" || { echo "$tarball lacks $file" >&2; exit 1; }
done
if tar -xzOf "$tarball" package/package.json | grep -q '"\./src/'; then
  echo "$tarball points its entries at the sources instead of the builds" >&2
  exit 1
fi
if tar -xzOf "$tarball" | grep -qE "workspace:|[\"']@drawcall/(merge|bake|bindless)[\"'/]"; then
  echo "$tarball names the workspace's internal packages instead of bundling them" >&2
  exit 1
fi
echo "$tarball: bundled, with no internal dependencies"
