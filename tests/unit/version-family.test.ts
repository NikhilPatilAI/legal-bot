import { describe, expect, it } from 'vitest';

import { instrumentFamilies } from '../../src/rag/retrieval/version-family.js';

// Titles and file names as they appear in the full corpus index.
const corpus = [
  [
    'act-2022',
    'CGST Act, 2017 as amended up to 01.01.2022',
    '04-gst/CGST-Act-2017-amended-01012022.pdf',
  ],
  ['act-2021', 'CGST-Act-Updated-01082021.pdf', '04-gst/CGST-Act-Updated-01082021.pdf'],
  ['igst-act', 'IGST Act, 2017 as amended up to 01.01.2022', '04-gst/IGST-Act-2017.pdf'],
  [
    'rules-part-a-2020',
    '15102020_CGST-Rules-2017-Part-A-Rules.pdf',
    '04-gst/15102020_CGST-Rules-2017-Part-A-Rules.pdf',
  ],
  [
    'rules-2022',
    'CGST Rules, 2017 as amended upto 01.01.2022 (Part-A Rules)',
    '04-gst/amended-01012022-CGST-Rules-2017-Part-A.pdf',
  ],
  [
    'rules-2017-08',
    'CGST-Rules-as-amended-upto-30082017.pdf',
    '04-gst/CGST-Rules-as-amended-upto-30082017.pdf',
  ],
  ['rules-2017-07', 'cgst-rules-01july2017.pdf', '04-gst/cgst-rules-01july2017.pdf'],
  ['rules-2018', 'cgst-rules-18042018.pdf', '04-gst/cgst-rules-18042018.pdf'],
  ['rules-full-name', 'Central Goods and Services Tax Rules, 2017', '04-gst/central-rules.pdf'],
  [
    'forms-2020',
    '15102020_CGST-Rules-2017-Part-B-Forms.pdf',
    '04-gst/15102020_CGST-Rules-2017-Part-B-Forms.pdf',
  ],
  [
    'forms-2022',
    '01012022-CGST-Rules-2017-amended-Part-B.pdf',
    '04-gst/01012022-CGST-Rules-2017-amended-Part-B.pdf',
  ],
  ['return-rules', '03062017-return-rules.pdf', '04-gst/03062017-return-rules.pdf'],
  [
    'maharashtra',
    'Maharashtra Goods and Services Tax Rules, 2017.',
    '04-gst/selected-state-law/x__Maharashtra__content.pdf',
  ],
  [
    'tamil-nadu',
    'TAMIL NADU GOODS AND SERVICES TAX RULES, 2017',
    '04-gst/selected-state-law/y__Tamil-Nadu__content.pdf',
  ],
  ['it-1961', 'Income-tax Act, 1961 as amended by Finance Act, 2026', '08-income-tax/a.pdf'],
  ['it-2025', 'Income-tax Act, 2025 as amended by Finance Act, 2026', '08-income-tax/b.pdf'],
  ['ocr-1', 'OCR 27.03.2014', '06-ibbi/ocr-1.pdf'],
  ['ocr-2', 'OCR 31.03.2014', '06-ibbi/ocr-2.pdf'],
].map(([documentId, title, relativeFilePath]) => ({
  documentId: documentId!,
  title: title!,
  relativeFilePath: relativeFilePath!,
}));
const family = instrumentFamilies(corpus);
const same = (...ids: string[]) => new Set(ids.map((id) => family.get(id))).size === 1;

describe('instrumentFamilies', () => {
  // Held-out-4 miss ho4-gst-76: a file name without the Act's year.
  it('joins a consolidation whose file name omits the year to the dated Act', () => {
    expect(same('act-2021', 'act-2022')).toBe(true);
  });

  // Held-out-4 miss ho4-gst-75: date prefixes, "Part A", "as amended" in file names.
  it('joins every consolidation of the CGST Rules, however its file is named', () => {
    expect(
      same(
        'rules-part-a-2020',
        'rules-2022',
        'rules-2017-08',
        'rules-2017-07',
        'rules-2018',
        'rules-full-name',
      ),
    ).toBe(true);
  });

  // Held-out-4 miss ho4-gst-98: separate June 2017 rule sets were later made
  // chapters of the CGST Rules, 2017.
  it('joins rule sets the CGST Rules absorbed', () => {
    expect(same('return-rules', 'rules-2022')).toBe(true);
  });

  it('keeps the forms (Part B) apart from the rules text, across consolidations', () => {
    expect(same('forms-2020', 'forms-2022')).toBe(true);
    expect(same('forms-2020', 'rules-2022')).toBe(false);
  });

  it('keeps state GST Rules, the IGST Act and same-name Acts of other years apart', () => {
    expect(same('maharashtra', 'rules-2022')).toBe(false);
    expect(same('tamil-nadu', 'rules-2022')).toBe(false);
    expect(same('maharashtra', 'tamil-nadu')).toBe(false);
    expect(same('igst-act', 'act-2022')).toBe(false);
    expect(same('it-1961', 'it-2025')).toBe(false);
    expect(same('rules-2022', 'act-2022')).toBe(false);
  });

  it('keeps the date when a title is little more than a date', () => {
    expect(same('ocr-1', 'ocr-2')).toBe(false);
  });
});
