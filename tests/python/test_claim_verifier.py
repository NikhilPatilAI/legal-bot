"""Claim verifier behaviour, including regressions for observed failure modes.

Every evidence text below is either a SYNTHETIC ENGINEERING FIXTURE (clearly
not a legal statement) or a short excerpt of the bundled Companies Act, 2013
reproduction. The claims are deliberately perturbed; the expected labels follow
from the perturbation, not from legal review.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Sequence
from typing import Any

import pytest

from legal_bot.types import RagEvidence
from legal_bot.verification.claim_verifier import (
    AnswerVerificationReport,
    DeterministicClaimVerifier,
    VerifiedClaim,
    extract_claims,
)

BASE = RagEvidence(
    chunk_id='chunk_fixture',
    document_id='legal_fixture',
    title='Fixture source',
    authority='fixture',
    section_identifier='1',
    section_heading=None,
    page_start=1,
    page_end=1,
    official_source_url=None,
    effective_date=None,
    retrieval_date='2026-09-28T00:00:00.000Z',
    sha256='b' * 64,
    legal_status='unknown',
    text='',
    score=1,
)


def evidence(**overrides: Any) -> RagEvidence:
    return dataclasses.replace(BASE, **overrides)


def verify(answer: str, sources: Sequence[RagEvidence], verifier: Any = None) -> AnswerVerificationReport:
    report: AnswerVerificationReport = asyncio.run((verifier or DeterministicClaimVerifier()).verify(answer, sources))
    return report


def status_of(answer: str, sources: Sequence[RagEvidence], verifier: Any = None) -> VerifiedClaim:
    report = verify(answer, sources, verifier)
    assert report.claim_count == 1
    return report.claims[0]


SECTION_149_SHORT = evidence(
    chunk_id='chunk_1',
    document_id='legal_test',
    title='The Companies Act, 2013',
    authority='ministry_of_corporate_affairs',
    section_identifier='149',
    section_heading='Company to have Board of Directors',
    page_start=98,
    page_end=99,
    official_source_url='https://www.mca.gov.in/example.pdf',
    retrieval_date='2026-09-01T12:54:17.027Z',
    sha256='a' * 64,
    text='Section 149 — Company to have Board of Directors. Every company shall have a minimum number of three directors in the case of a public company, two directors in the case of a private company, and one director in the case of a One Person Company, and a maximum of fifteen directors.',
    score=100,
)


class Classifier:
    def __init__(self, verdict: str | None = None, error: Exception | None = None) -> None:
        self.verdict = verdict
        self.error = error

    async def classify(self, claim: str, sources: Sequence[RagEvidence]) -> str:
        if self.error:
            raise self.error
        assert self.verdict is not None
        return self.verdict


# --- basic behaviour -------------------------------------------------------


def test_extract_claims_splits_prose_and_list_items_and_drops_disclaimers_and_headings() -> None:
    answer = '\n'.join(
        [
            '## Summary',
            'A public company must have at least three directors.',
            '- The maximum number of directors is fifteen without a special resolution.',
            'Legal information only; not legal advice.',
        ]
    )
    claims = extract_claims(answer, 25)
    assert len(claims) == 2
    assert 'three directors' in claims[0]
    assert not any('not legal advice' in claim for claim in claims)


def test_supported_when_content_appears_in_evidence() -> None:
    report = verify('A public company must have a minimum number of three directors.', [SECTION_149_SHORT])
    assert report.claim_count == 1
    assert report.supported_claim_count == 1
    assert report.claims[0].status == 'supported'


def test_flags_a_fabricated_section_citation() -> None:
    report = verify('Section 402 requires a company to appoint three directors.', [SECTION_149_SHORT])
    assert report.unverified_citation_count == 1
    assert report.claims[0].status == 'unverified_citation'
    assert report.citation_support_rate < 1


def test_flags_a_quotation_not_in_any_source() -> None:
    report = verify(
        'The Act says "every company must appoint a compliance robot for each branch office".', [SECTION_149_SHORT]
    )
    assert report.unverified_quotation_count == 1
    assert report.claims[0].status == 'unverified_quotation'


def test_unrelated_statement_is_unsupported() -> None:
    report = verify(
        'Quarterly greenhouse emission audits are mandatory for every partnership firm.', [SECTION_149_SHORT]
    )
    assert report.unsupported_claim_count == 1
    assert report.claims[0].status == 'unsupported'


def test_classifier_can_downgrade_but_never_fabricate_support() -> None:
    downgrade = verify(
        'A public company must have a minimum number of three directors.',
        [SECTION_149_SHORT],
        DeterministicClaimVerifier(classifier=Classifier('contradicted')),
    )
    assert downgrade.verifier_mode == 'deterministic_plus_semantic'
    assert downgrade.claims[0].status == 'contradicted'
    unsupported = verify(
        'Quarterly greenhouse emission audits are mandatory for every partnership firm.',
        [SECTION_149_SHORT],
        DeterministicClaimVerifier(classifier=Classifier('supported')),
    )
    # Deterministic check found no support, so the classifier cannot upgrade it.
    assert unsupported.claims[0].status == 'unsupported'


def test_throwing_classifier_is_reported_as_unverified() -> None:
    report = verify(
        'A public company must have a minimum number of three directors.',
        [SECTION_149_SHORT],
        DeterministicClaimVerifier(classifier=Classifier(error=RuntimeError('provider down'))),
    )
    assert report.claims[0].status == 'unverified'
    assert 'semantic_unavailable' in report.claims[0].reasons
    assert report.unverified_claim_count == 1


# --- verbatim substitution (synthetic statute text, not law) ---------------

SUBSTITUTION_SOURCE = dataclasses.replace(
    SECTION_149_SHORT,
    section_identifier='9',
    text='Section 9 — Fixture. Every listed public company shall place the annual report before the Board of Directors within thirty days from the date of incorporation, and he shall file it with the Registrar.',
)


@pytest.mark.parametrize(
    'claim',
    [
        'Every listed private company shall place the annual report before the Board of Directors within thirty days from the date of incorporation.',
        'Every listed public company shall place the annual report before the auditor within thirty days from the date of incorporation.',
        'Every unlisted public company shall place the annual report before the Board of Directors within thirty days from the date of incorporation.',
        'Every listed public company shall place the annual report before the Board of Directors within thirty days from the date of dissolution.',
    ],
)
def test_copied_sentence_with_one_term_swapped_is_not_supported(claim: str) -> None:
    result = verify(claim, [SUBSTITUTION_SOURCE]).claims[0]
    assert (result.status, result.reasons) == ('unsupported', ['verbatim_substitution'])


@pytest.mark.parametrize(
    'claim',
    [
        'Every listed public company shall place the annual report before the Board of Directors within thirty days from the date of incorporation.',
        'The company shall file it with the Registrar.',
        'Under Section 9, every listed public company shall place the annual report before the Board of Directors within thirty days from the date of incorporation.',
    ],
)
def test_copy_that_names_a_pronoun_or_adds_a_citation_is_supported(claim: str) -> None:
    assert verify(claim, [SUBSTITUTION_SOURCE]).claims[0].status == 'supported'


def test_loose_paraphrase_is_left_to_the_ordinary_checks() -> None:
    result = verify(
        'A listed public company must put its annual report before its board within thirty days of being incorporated.',
        [SUBSTITUTION_SOURCE],
    ).claims[0]
    assert 'verbatim_substitution' not in result.reasons


# --- regressions (synthetic perturbations) ---------------------------------

# Synthetic engineering fixture: not a statement of any real law.
SYNTHETIC_OBLIGATION = evidence(
    chunk_id='chunk_synthetic_obligation',
    section_identifier='901',
    text='Section 901. The applicant must submit the annual compliance report to the registrar within thirty days after the close of the financial year.',
)
# Excerpts of the bundled Companies Act, 2013 reproduction (Sections 149, 173, 188).
SECTION_149 = evidence(
    chunk_id='chunk_149',
    section_identifier='149',
    section_heading='Company to have Board of Directors',
    text='Section 149 — Company to have Board of Directors. (1) Every company shall have a Board of Directors consisting of individuals as directors and shall have a minimum number of three directors in the case of a public company, two directors in the case of a private company, and one director in the case of a One Person Company; and a maximum of fifteen directors: Provided that a company may appoint more than fifteen directors after passing a special resolution.',
)
SECTION_173 = evidence(
    chunk_id='chunk_173',
    section_identifier='173',
    section_heading='Meetings of Board',
    text='Section 173 — Meetings of Board. (1) Every company shall hold the first meeting of the Board of Directors within thirty days of the date of its incorporation and thereafter hold a minimum number of four meetings of its Board of Directors every year in such a manner that not more than one hundred and twenty days shall intervene between two consecutive meetings of the Board.',
)
SECTION_188 = evidence(
    chunk_id='chunk_188',
    section_identifier='188',
    section_heading='Related party transactions',
    text='Section 188 — Related party transactions. (1) Except with the consent of the Board of Directors given by a resolution at a meeting of the Board, no company shall enter into any contract or arrangement with a related party with respect to sale, purchase or supply of any goods or materials: Provided also that nothing in this sub-section shall apply to any transactions entered into by the company in its ordinary course of business other than transactions which are not on an arm length basis.',
)
SECTION_173_PROVISO = evidence(
    chunk_id='chunk_173_5',
    section_identifier='173',
    text='Section 173 — Meetings of Board. (5) A One Person Company, small company and dormant company shall be deemed to have complied with the provisions of this section if at least one meeting of the Board of Directors has been conducted in each half of a calendar year: Provided that nothing contained in this sub-section and in section 174 shall apply to One Person Company in which there is only one director on its Board of Directors.',
)
TRADE_MARK_PAGE = evidence(
    chunk_id='chunk_page_12',
    section_identifier='Page 12',
    text='21. (1) Any person may, within three months from the date of the advertisement of an application for registration, give notice in writing to the Registrar of opposition to the registration.',
)
MIXED_CLAUSES = evidence(
    chunk_id='chunk_mixed',
    section_identifier='Page 3',
    text='(2) Within two months from the receipt of the notice of objection, the applicant shall send to the registrar a counter-statement of the grounds on which he relies, and if he does not do so he shall be deemed to have abandoned his application.',
)
PERIOD_DEFINITION = evidence(
    chunk_id='chunk_period',
    section_identifier='Page 2',
    text='(1) For the purposes of this Code, “reporting period” means the twelve months period of the year commencing on the 1st April.',
)
CAP = evidence(
    chunk_id='chunk_cap',
    section_identifier='Page 11',
    text='(1) No person shall hold office as a member, including any alternate membership, in more than twenty boards at the same time: Provided that the maximum number of public boards in which a person can be appointed as a member shall not exceed ten.',
)
APPROVAL = evidence(
    chunk_id='chunk_approval',
    section_identifier='913',
    text='913. Shifting of office.— (1) The alteration of the charter relating to the place of the registered office from one region to another shall not have any effect unless it is approved by the Central Registry on an application in such form and manner as may be prescribed.',
)
NEIGHBOUR = evidence(
    chunk_id='chunk_neighbour',
    section_identifier='914',
    text='914. Effect of alteration.— (1) Every alteration of the charter of a society shall be registered with the Central Registry within thirty days of the alteration and the charter as altered shall be the charter of the society.',
)
CIRCULAR = evidence(
    chunk_id='chunk_circular',
    title='Relaxation in the Fixture Regulations',
    section_identifier='Page 1',
    text='CIRCULAR REG/HO/CIR/P/2020/69 April 23, 2020 To All Listed Entities. Accordingly the words "one year" shall be read as "six months" in the said regulation.',
)

SUPPORTED: list[tuple[str, str, list[RagEvidence]]] = [
    (
        'affirmative synthetic obligation (control)',
        'The applicant must submit the annual compliance report to the registrar.',
        [SYNTHETIC_OBLIGATION],
    ),
    (
        'verbatim sentence mentioning a section that was not retrieved',
        'Provided that nothing contained in this sub-section and in section 174 shall apply to One Person Company in which there is only one director on its Board of Directors.',
        [SECTION_173_PROVISO],
    ),
    (
        'section citation bound to a page whose text contains that section',
        'Under Section 21, any person may give notice of opposition within three months from the date of the advertisement.',
        [TRADE_MARK_PAGE],
    ),
    (
        'polarity compared with the restated clause',
        'The applicant shall send to the registrar a counter-statement of the grounds on which he relies within two months from the receipt of the notice of objection.',
        [MIXED_CLAUSES],
    ),
    (
        'definition by exclusion restated with "not"',
        'A routine filing means a filing that is not an annual filing.',
        [
            evidence(
                chunk_id='chunk_exclusion',
                section_identifier='Page 4',
                text='(j) "routine filing" means a filing other than an annual filing and includes a correction filing.',
            )
        ],
    ),
    (
        'form codes are not quantities',
        'The counter-statement shall be filed in Form AB-6 with the prescribed fee.',
        [
            evidence(
                chunk_id='chunk_form',
                section_identifier='Page 9',
                text='The counter-statement shall be filed in Form AB-6 with the prescribed fee.',
            )
        ],
    ),
    (
        'numeric cap restated positively',
        'A person may hold office as a member, including alternate membership, in up to 20 boards at the same time.',
        [CAP],
    ),
    (
        'proviso cap restated as a maximum',
        'The maximum number of public boards in which a person may be appointed as a member is 10.',
        [CAP],
    ),
    (
        'faithful restatement bound to the right cited section (control)',
        'Section 173 requires every company to hold a minimum number of four meetings of its Board every year.',
        [SECTION_149, SECTION_173],
    ),
    (
        'exact copy keeps "shall"',
        'Every alteration of the charter of a society shall be registered with the Central Registry within thirty days of the alteration.',
        [NEIGHBOUR],
    ),
    (
        'verbatim sentence attributed to the right section',
        'Under Section 913, the alteration of the charter relating to the place of the registered office from one region to another shall not have any effect unless it is approved by the Central Registry.',
        [APPROVAL, NEIGHBOUR],
    ),
    (
        'instrument date stated in the passage header',
        'Under the April 23, 2020 circular, the words "one year" were to be read as "six months".',
        [CIRCULAR],
    ),
    (
        'reference to the evidence itself is ignored',
        'Based on the supplied transition FAQ, every alteration of the charter of a society shall be registered with the Central Registry within thirty days of the alteration.',
        [NEIGHBOUR],
    ),
]

NOT_SUPPORTED: list[tuple[str, str, list[RagEvidence]]] = [
    (
        'negated obligation',
        'The applicant must not submit the annual compliance report to the registrar.',
        [SYNTHETIC_OBLIGATION],
    ),
    (
        'altered deadline',
        'The applicant must submit the annual compliance report within ninety days after the close of the financial year.',
        [SYNTHETIC_OBLIGATION],
    ),
    (
        'altered numeric threshold',
        'A public company must have a minimum number of five directors.',
        [SECTION_149],
    ),
    (
        'mandatory rule restated as permissive',
        'A company may hold four meetings of its Board of Directors every year.',
        [SECTION_173],
    ),
    (
        'claim that denies the exception in the cited passage',
        'Under Section 188, every related party contract requires consent of the Board of Directors without exception.',
        [SECTION_188],
    ),
    (
        'claim bound to the wrong cited passage',
        'Section 149 requires every company to hold a minimum number of four meetings of its Board every year.',
        [SECTION_149, SECTION_173],
    ),
    (
        'cited section with incidental lexical overlap',
        'Section 149 requires every company to file quarterly greenhouse emission audits.',
        [SECTION_149],
    ),
    (
        'unsupported conclusion around a genuine quotation',
        'Because Section 149 provides "a maximum of fifteen directors", a private company needs no directors at all.',
        [SECTION_149],
    ),
    (
        'negated clause of a mixed sentence',
        'The applicant shall not send to the registrar a counter-statement of the grounds on which he relies within two months from the receipt of the notice of objection.',
        [MIXED_CLAUSES],
    ),
    (
        'lifted cap',
        'A person may hold office as a member, including alternate membership, in more than twenty boards at the same time.',
        [CAP],
    ),
    (
        'raised cap',
        'A person may hold office as a member, including alternate membership, in up to 30 boards at the same time.',
        [CAP],
    ),
    (
        'cap does not hide a negation',
        'The interim manager shall not appoint a panel of members with such number of members as he may determine, but not exceeding seven.',
        [
            evidence(
                chunk_id='chunk_committee',
                section_identifier='Page 12',
                text='The interim manager shall appoint a panel of members with such number of members as he may determine, but not exceeding seven.',
            )
        ],
    ),
    (
        'cap does not hide a modality change',
        'In reckoning any such period of thirty days, no account may be taken of any period during which the council is adjourned for more than four consecutive days.',
        [
            evidence(
                chunk_id='chunk_reckoning',
                section_identifier='Page 13',
                text='In reckoning any such period of thirty days, no account shall be taken of any period during which the council is adjourned for more than four consecutive days.',
            )
        ],
    ),
    (
        'changed period in a circular',
        'Under the April 23, 2020 circular, the words "one year" were to be read as "three months".',
        [CIRCULAR],
    ),
    (
        'verbatim copy with "shall" changed to "may"',
        'Every alteration of the charter of a society may be registered with the Central Registry within thirty days of the alteration.',
        [NEIGHBOUR],
    ),
]

MEETING = evidence(
    chunk_id='chunk_meeting',
    section_identifier='Page 71',
    text='96. Annual general meeting. (1) Every society shall in each year hold, in addition to any other meetings, a general meeting as its annual general meeting and shall specify the meeting as such in the notices calling it. Provided also that not more than fifteen months shall elapse between the date of one annual general meeting of a society and that of the next.',
)
SUPPORTED.append(
    (
        'number in a proviso when the claim names the source',
        'Under Section 96 of the Societies Code, 2013, the maximum gap between the dates of two annual general meetings is 15 months.',
        [MEETING],
    )
)
NOT_SUPPORTED.append(
    (
        'changed number in a proviso',
        'Under Section 96 of the Societies Code, 2013, the maximum gap between the dates of two annual general meetings is 18 months.',
        [MEETING],
    )
)


@pytest.mark.parametrize(('case', 'claim', 'sources'), SUPPORTED, ids=[item[0] for item in SUPPORTED])
def test_supported(case: str, claim: str, sources: list[RagEvidence]) -> None:
    assert status_of(claim, sources).status == 'supported'


@pytest.mark.parametrize(('case', 'claim', 'sources'), NOT_SUPPORTED, ids=[item[0] for item in NOT_SUPPORTED])
def test_not_supported(case: str, claim: str, sources: list[RagEvidence]) -> None:
    assert status_of(claim, sources).status != 'supported'


def test_still_flags_a_fabricated_section_citation() -> None:
    assert (
        status_of('Section 402 requires a company to appoint three directors.', [SECTION_149]).status
        == 'unverified_citation'
    )


def test_unavailable_classifier_is_not_supported() -> None:
    claim = status_of(
        'A public company must have a minimum number of three directors.',
        [SECTION_149],
        DeterministicClaimVerifier(classifier=Classifier(error=RuntimeError('provider unavailable'))),
    )
    assert claim.status != 'supported'


def test_rejects_a_claim_citing_a_section_only_mentioned_in_the_evidence() -> None:
    proviso = evidence(
        chunk_id='chunk_173_5',
        section_identifier='173',
        text='Section 173 — Meetings of Board. Provided that nothing contained in this sub-section and in section 174 shall apply to One Person Company in which there is only one director on its Board of Directors.',
    )
    claim = status_of('Section 174 requires a quorum of one third of the total strength of the Board.', [proviso])
    assert claim.status == 'unverified_citation'


def test_rejects_a_page_citation_of_a_section_the_page_never_names() -> None:
    claim = status_of(
        'Under Section 57, any person may give notice of opposition within three months from the date of the advertisement.',
        [TRADE_MARK_PAGE],
    )
    assert claim.status == 'unverified_citation'


def test_accepts_list_items_restating_exclusions_under_an_exclusion_lead_in() -> None:
    # Synthetic engineering fixture shaped like a definition with exclusions.
    definition = evidence(
        chunk_id='chunk_definition',
        section_identifier='Page 7',
        text='(v) "resident person" means a person residing in the territory for more than one hundred and eighty-two days during the preceding year but does not include a person who has gone out of the territory for taking up employment outside the territory.',
    )
    report = verify(
        '\n'.join(
            [
                'A resident person is someone residing in the territory for more than one hundred and eighty-two days during the preceding year, subject to these exclusions:',
                '- a person who has gone out of the territory for taking up employment outside the territory.',
            ]
        ),
        [definition],
    )
    assert [claim.status for claim in report.claims] == ['supported', 'supported']


def test_accepts_a_verbatim_block_quotation_of_a_definition() -> None:
    definition = evidence(
        chunk_id='chunk_quote',
        section_identifier='Page 7',
        text='(v) "resident person" means (i) a person residing in the territory for more than one hundred and eighty-two days during the preceding year but does not include a person who has gone out of the territory.',
    )
    report = verify(
        '> (i) a person residing in the territory for more than one hundred and eighty-two days during the preceding year”',
        [definition],
    )
    assert [claim.status for claim in report.claims] == ['supported']


def test_reads_1st_april_and_1_april_as_the_same_date() -> None:
    report = verify(
        '\n'.join(
            [
                'A reporting period means the twelve months period of the year commencing on 1 April.',
                '> “For the purposes of this Code, ‘reporting period’ means the twelve months period of the year commencing on the 1st April.”',
            ]
        ),
        [PERIOD_DEFINITION],
    )
    assert [claim.status for claim in report.claims] == ['supported', 'supported']


def test_added_date_is_unsupported_and_changed_date_is_contradicted() -> None:
    added = status_of(
        'A reporting period means the twelve months period of the year commencing on 1 April and ending on 31 March.',
        [PERIOD_DEFINITION],
    )
    assert added.status == 'unsupported'
    changed = status_of(
        'A reporting period means the twelve months period of the year commencing on 1 July.', [PERIOD_DEFINITION]
    )
    assert changed.status == 'contradicted'


def test_statements_about_the_material_are_not_checked_unless_they_carry_a_claim() -> None:
    report = verify(
        '\n'.join(
            [
                'The supplied evidence does not state the applicable transfer deadline.',
                'Those details should be verified against the current statutory text.',
                'The penalty is two hundred rupees per day, which should be verified.',
            ]
        ),
        [SYNTHETIC_OBLIGATION],
    )
    assert [claim.text for claim in report.claims] == [
        'The penalty is two hundred rupees per day, which should be verified.'
    ]
    assert report.claims[0].status != 'supported'


def test_a_sentence_ends_at_a_closing_quotation_mark() -> None:
    report = verify(
        'The definition "limits the number of its members to two hundred." The supplied evidence does not state the minimum number of persons.',
        [CAP],
    )
    assert [claim.text for claim in report.claims] == [
        'The definition "limits the number of its members to two hundred."'
    ]


def test_verbatim_copy_with_its_negation_removed_is_contradicted() -> None:
    claim = status_of(
        'The alteration of the charter relating to the place of the registered office from one region to another shall have any effect unless it is approved by the Central Registry.',
        [APPROVAL],
    )
    assert claim.status == 'contradicted'
    assert 'verbatim_edit' in claim.reasons


def test_verbatim_sentence_attributed_to_the_neighbouring_section() -> None:
    wrong = status_of(
        'Under Section 914, the alteration of the charter relating to the place of the registered office from one region to another shall not have any effect unless it is approved by the Central Registry.',
        [APPROVAL, NEIGHBOUR],
    )
    assert wrong.status == 'unverified_citation'
    assert 'cited_section_mismatch' in wrong.reasons


def test_four_digit_invented_section_is_a_citation() -> None:
    claim = status_of(
        'Under Section 9913, every alteration of the charter of a society shall be registered with the Central Registry within thirty days of the alteration.',
        [NEIGHBOUR],
    )
    assert claim.status == 'unverified_citation'


def test_quotation_may_omit_an_amendment_insertion_but_not_add_words() -> None:
    rule = evidence(
        chunk_id='chunk_insertion',
        section_identifier='Page 90',
        text='(9) Any amount deducted under section 51 and claimed [in FORM X-02] 143 by the registered person shall be credited to his electronic cash ledger on the 1 st April.',
    )
    quoted = verify(
        '"Any amount deducted under section 51 and claimed by the registered person shall be credited to his electronic cash ledger on the 1st April."',
        [rule],
    )
    assert quoted.claims[0].status != 'unverified_quotation'
    invented = verify(
        '"Any amount deducted under section 51 and claimed by the registered person shall be credited to his electronic cash ledger within seven days."',
        [rule],
    )
    assert invented.claims[0].status == 'unverified_quotation'


def test_a_sentence_only_about_the_supplied_materials_has_no_claims() -> None:
    assert verify('This answer relies only on the supplied materials.', [NEIGHBOUR]).claim_count == 0
