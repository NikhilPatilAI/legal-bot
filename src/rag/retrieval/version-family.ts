// Which documents are versions of the same legal instrument.
//
// The corpus holds many consolidations of one law, named inconsistently:
// "CGST Rules, 2017 as amended upto 01.01.2022 (Part-A Rules)",
// "15102020_CGST-Rules-2017-Part-A-Rules.pdf", "cgst-rules-01july2017.pdf".
// The scorer accepts an answer that cites any version containing the expected
// facts, so these must fall into one family. Different instruments must not:
// state GST Rules, the IGST Act, and Acts of the same name but another year.

export interface IndexedDocument {
  documentId: string;
  title: string;
}

const MONTH = '(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*';

// Separate rule sets that were later made chapters of a consolidated
// instrument. Listed by hand, each with its reason; only families present in
// the corpus index are listed.
const ABSORBED_INTO: ReadonlyMap<string, string> = new Map([
  // GST Council-approved rule sets published in June 2017 before the CGST
  // Rules, 2017 consolidated them (returns and transition chapters).
  ['return rules', 'cgst rules'],
  ['transition rules', 'cgst rules'],
]);

// Official long names that the corpus also spells as abbreviations.
const LONG_NAMES: ReadonlyArray<readonly [RegExp, string]> = [
  [/\bcentral goods and services tax\b/gu, 'cgst'],
  [/\bintegrated goods and services tax\b/gu, 'igst'],
  [/\bunion territory goods and services tax\b/gu, 'utgst'],
];

/** The family of one document, before families without a year are joined. */
export function instrumentFamily(title: string): string {
  let text = title
    .normalize('NFKC')
    .replace(/\.pdf$/iu, '')
    .replace(/[-_]+/gu, ' ');
  // Everything from a version phrase onwards describes the version.
  text = text.replace(
    /\s*[([]?\s*\b(?:as\s+amended\s+(?:up\s*to|upto|by)|amended\s+up\s*to|amended\s+upto|up\s*to|upto|updated(?:\s+as)?\s+on|last\s+amended\s+on|as\s+on|effective\s+from)\b.*$/iu,
    '',
  );
  let family = text
    .replace(/([a-z])([A-Z])/gu, '$1 $2')
    .replace(/([A-Za-z])(\d)/gu, '$1 $2')
    .replace(/(\d)([A-Za-z])/gu, '$1 $2')
    .toLocaleLowerCase('en-US')
    .replace(/\d{1,2}[./-]\d{1,2}[./-](?:19|20)\d{2}/gu, ' ')
    .replace(/[^a-z0-9]+/gu, ' ')
    // File-size labels ("1005.21 KB") and compact dates ("15102020", "01 july").
    .replace(/\b\d+(?: \d+)? kb\b/gu, ' ')
    .replace(/\b\d{8}\b/gu, ' ')
    .replace(new RegExp(`\\b\\d{1,2}(?: st| nd| rd| th)? ${MONTH}\\b`, 'gu'), ' ')
    .replace(/\b(?:updated|amended)\b/gu, ' ');
  for (const [pattern, short] of LONG_NAMES) family = family.replace(pattern, short);
  family = family
    // "Part A" is the rules text; "Part B" is the forms, a separate document.
    .replace(/\bpart a\b/gu, ' ')
    .replace(/\bpart b\b/gu, ' forms ')
    .replace(/\s+/gu, ' ')
    .trim()
    .replace(/^the /u, '');
  family = family
    .split(' ')
    .filter((word, index, words) => words.indexOf(word) === index)
    .join(' ');
  // A title that is little more than a date ("OCR 27.03.2014") names a
  // document, not an instrument with versions: keep it whole.
  return family.split(' ').length >= 2
    ? family
    : title
        .normalize('NFKC')
        .toLocaleLowerCase('en-US')
        .replace(/[^a-z0-9]+/gu, ' ')
        .trim();
}

/**
 * Family of every document. A family without a year joins the dated family of
 * the same name only when exactly one year exists, so the Income-tax Acts of
 * 1961 and 2025 stay apart.
 */
export function instrumentFamilies(
  documents: readonly IndexedDocument[],
): ReadonlyMap<string, string> {
  const families = new Map<string, string>();
  for (const document of documents) {
    let family = instrumentFamily(document.title);
    const absorbed = ABSORBED_INTO.get(family.replace(/ (?:19|20)\d{2}$/u, ''));
    if (absorbed) family = absorbed;
    families.set(document.documentId, family);
  }
  const years = new Map<string, Set<string>>();
  for (const family of families.values()) {
    const match = /^(.*) ((?:19|20)\d{2})$/u.exec(family);
    if (match) years.set(match[1]!, (years.get(match[1]!) ?? new Set()).add(match[2]!));
  }
  for (const [documentId, family] of families) {
    const only = years.get(family);
    if (only?.size === 1) families.set(documentId, `${family} ${[...only][0]!}`);
  }
  return families;
}
