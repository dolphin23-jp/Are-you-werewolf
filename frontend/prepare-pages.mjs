// Pages serves only the compiled UI, the rules engine and its local opponents.
// No server application, provider code, environment files or runtime CDN.
import { copyFile, mkdir, readFile, readdir, writeFile } from "node:fs/promises";

const dest = "dist-pages/runtime";
await mkdir(dest, { recursive: true });
const pkg = "node_modules/pyodide";
const { version } = JSON.parse(await readFile(`${pkg}/package.json`, "utf8"));
for (const file of ["pyodide.js", "pyodide.asm.js", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"]) {
  await copyFile(`${pkg}/${file}`, `${dest}/${file}`);
}
const sources = {};
for (const name of ["__init__.py", ...(await readdir("../backend/app/engine"))
  .filter((file) => file.endsWith(".py")).map((file) => "engine/" + file),
  "pages/__init__.py", "pages/bots.py", "pages/session.py", "pages/history_bots.py",
  "pages/phrasebook.py", "pages/phrases.py", "pages/dialogue.py", "pages/pack.py", "pages/counsel.py", "pages/voices.py",
  "pages/reasoning.py", "pages/solver.py", "pages/debate.py", "pages/exchange.py",
  "ai/personalities.py", "ai/decision_profiles.py",
  "ai/reaction_context.py", "ai/social.py", "ai/social_text.py",
  "ai/board_weights.py", "ai/board_history.py", "ai/ballot_links.py",
  "ai/progression.py", "ai/progression_counts.py", "ai/reassessment.py",
  ...["evidence", "facts", "observations", "perspectives", "timeline",
    "belief/corrections", "belief/engine", "belief/ranking", "belief/state", "belief/traits",
    "solver/backend", "solver/builder"].map((file) => "ai/reasoning/" + file + ".py"),
  ...(await readdir("../backend/app/ai/reasoning/solver/rules"))
    .filter((file) => file.endsWith(".py")).map((file) => "ai/reasoning/solver/rules/" + file),
  "ai/execution_plan.py", "ai/fox_risk.py", "ai/fox_history.py", "ai/fox_discovery.py", "ai/seer_evaluation.py", "ai/board_signals.py", "ai/village.py", "ai/reasoning/belief/utility.py"]) {
  sources["app/" + name] = await readFile("../backend/app/" + name, "utf8");
}
// Only the listed reasoning modules run in the browser. The server package
// initializers load providers and solver dependencies that the mock never uses.
for (const dir of ["ai", "ai/reasoning", "ai/reasoning/belief", "ai/reasoning/solver"]) {
  sources[`app/${dir}/__init__.py`] = "";
}
await writeFile(`${dest}/game.json`, JSON.stringify(sources));
await writeFile(`${dest}/NOTICE.txt`, `Pyodide ${version} (MPL-2.0), unmodified binaries
Source and licenses: https://github.com/pyodide/pyodide/tree/${version}
https://www.mozilla.org/en-US/MPL/2.0/
CPython and standard library: https://docs.python.org/3/license.html
`);
await writeFile("dist-pages/.nojekyll", "");
