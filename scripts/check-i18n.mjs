import { readFile } from 'node:fs/promises';

/* Dictionary completeness: every key the app can ask for must exist in
   BOTH languages, and every key in the dictionary must be reachable.
   Keys reach the checker four ways:
   - literal t('key') calls in app.js and wizard.js,
   - data-i18n / data-i18n-aria attributes in index.html,
   - data-help="panel" tooltips (help.<panel>) in index.html,
   - dynamic families expanded from the code lists in the sources:
     coach.<code>.* (error codes in shapes.js + training-options.js;
     .fix only for codes with a case in coachFixApply),
     palette.<type>.name/.desc (BLOCK_TYPES in app.js),
     dataset.<id> (KNOWN_DATASETS in app.js),
     diag.code.<code>.title/.detail (DIAG_CODES in app.js).
   As a final net, any quoted string literal in app.js or index.html that
   exactly equals a dictionary key (e.g. labelKey values in AB_PRESETS)
   also counts as a use. */

const dictionaryUrl = new URL('../assets/js/i18n.js', import.meta.url);
const appUrl = new URL('../assets/js/app.js', import.meta.url);
const wizardUrl = new URL('../assets/js/wizard.js', import.meta.url);
const indexUrl = new URL('../index.html', import.meta.url);
const shapesUrl = new URL('../assets/js/shapes.js', import.meta.url);
const trainingOptionsUrl = new URL('../assets/js/training-options.js', import.meta.url);

const literalTCall = /(?<![\w$])t\s*\(\s*(?:'([^'\r\n]*)'|"([^"\r\n]*)")\s*(?=[,)])/g;

function allMatches(re, source) {
  return [...source.matchAll(re)].map((m) => m[1]);
}
/* Quoted strings inside a `const NAME = [...]` / `new Set([...])` literal. */
function stringList(source, name) {
  const m = source.match(new RegExp(`${name}\\s*=\\s*(?:new Set\\()?\\[([^\\]]*)\\]`));
  if (!m) return [];
  return allMatches(/'([^']+)'/g, m[1]);
}

async function checkI18n() {
  const { STRINGS } = await import(dictionaryUrl.href);
  const [app, wizard, index, shapes, trainingOptions] = await Promise.all(
    [appUrl, wizardUrl, indexUrl, shapesUrl, trainingOptionsUrl].map((u) => readFile(u, 'utf8')));

  const usedKeys = new Set([app, wizard].flatMap((source) => allMatches(literalTCall, source)));
  for (const key of allMatches(/data-i18n(?:-aria)?="([^"]+)"/g, index)) usedKeys.add(key);
  for (const panel of allMatches(/data-help="([^"]+)"/g, index)) usedKeys.add(`help.${panel}`);

  const codes = new Set([
    ...allMatches(/code:\s*'([a-z0-9-]+)'/g, shapes),
    ...allMatches(/code:\s*'([a-z0-9-]+)'/g, trainingOptions),
    // shapes.js passes the code as the 2nd arg of its error()/warn() helpers
    ...allMatches(/(?:error|warn)\([^,]+,\s*'([a-z0-9-]+)'/g, shapes),
  ]);
  const fixCodes = new Set(allMatches(/case\s+'([a-z0-9-]+)':/g, app));
  for (const code of codes) {
    usedKeys.add(`coach.${code}.title`);
    usedKeys.add(`coach.${code}.explain`);
    usedKeys.add(`coach.${code}.steps`);
    if (fixCodes.has(code)) usedKeys.add(`coach.${code}.fix`);
  }
  for (const type of stringList(app, 'BLOCK_TYPES')) {
    usedKeys.add(`palette.${type}.name`);
    usedKeys.add(`palette.${type}.desc`);
  }
  for (const id of stringList(app, 'KNOWN_DATASETS')) usedKeys.add(`dataset.${id}`);
  for (const code of stringList(app, 'DIAG_CODES')) {
    usedKeys.add(`diag.code.${code}.title`);
    usedKeys.add(`diag.code.${code}.detail`);
  }

  const failures = [];
  for (const language of ['en', 'zh']) {
    const dictionary = STRINGS?.[language];
    const isDictionary = dictionary && typeof dictionary === 'object' && !Array.isArray(dictionary);
    if (!isDictionary) failures.push(`Missing dictionary for ${language} in STRINGS.`);

    const dictionaryKeys = Object.keys(isDictionary ? dictionary : {}).sort();
    const keys = new Set(dictionaryKeys);
    for (const key of [...usedKeys].sort()) {
      if (!keys.has(key)) failures.push(`Missing key ${JSON.stringify(key)} in ${language}.`);
    }
    // quoted-literal net: a key written as a string anywhere counts as used
    // (covers labelKey / nameKey values in AB_PRESETS and similar).
    const quoted = new Set([
      ...allMatches(/'([^'\r\n]+)'/g, app), ...allMatches(/"([^"\r\n]+)"/g, app),
      ...allMatches(/'([^'\r\n]+)'/g, index), ...allMatches(/"([^"\r\n]+)"/g, index),
    ]);
    for (const key of dictionaryKeys) {
      if (!usedKeys.has(key) && !quoted.has(key)) failures.push(`Unused key ${JSON.stringify(key)} in ${language}.`);
    }
  }

  if (failures.length) {
    console.error(failures.join('\n'));
    return 1;
  }
  console.log(`i18n check passed for ${usedKeys.size} keys in en and zh.`);
  return 0;
}

try {
  process.exitCode = await checkI18n();
} catch (error) {
  if (error?.code === 'ERR_MODULE_NOT_FOUND' && error.url === dictionaryUrl.href) {
    console.error('The i18n dictionary (assets/js/i18n.js) is not present yet.');
  } else {
    console.error(`i18n check could not run. ${error?.message ?? error}`);
  }
  process.exitCode = 1;
}
