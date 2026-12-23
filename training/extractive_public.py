"""Permitted federal PDF sources and source-specific extraction for QA labels."""
import json
import re
from collections import defaultdict
from pathlib import Path

from backend.app.tables import SPAN
from training.extractive_dataset import answer_span, contains_phrase, example


USGS_TERMS = 'https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits'
MINERALS = ('bauxite-alumina', 'cobalt', 'copper', 'fluorspar', 'gold', 'gypsum', 'helium',
            'iodine', 'lithium', 'nickel', 'salt', 'silver', 'tungsten', 'zinc')
GUIDES = {
    'nara-essential-records': ('validation', 'nara-essential-records-guide', 'policy',
                               'https://www.archives.gov/files/records-mgmt/essential-records/essential-records-guide.pdf',
                               'National Archives and Records Administration', 'CC0 1.0 for NARA-produced text',
                               'https://www.archives.gov/global-pages/privacy.html'),
    'census-tools-guide': ('test', 'census-statistics-in-schools-tools', 'manual',
                           'https://www.census.gov/content/dam/Census/programs-surveys/sis/resources/guide-to-tools.pdf',
                           'U.S. Census Bureau, Statistics in Schools', 'U.S. public-domain Bureau-authored text',
                           'https://www2.census.gov/foia/ds_policies/ds027.pdf'),
    'usgs-maine-elevation': ('test', 'usgs-3dep-state-economy-fact-sheets', 'report',
                            'https://pubs.usgs.gov/fs/2023/3036/fs20233036.pdf',
                            'U.S. Geological Survey, 3D Elevation Program supporting Maine’s economy',
                            'U.S. public-domain USGS-authored fact sheet text', USGS_TERMS),
}


def public_sources():
    pins = json.loads(Path(__file__).with_name('extractive_source_hashes.json').read_text(encoding='utf-8'))
    for key in MINERALS:
        yield key, dict(split='train', document_group='usgs-mineral-commodity-summaries', document_type='table',
                        url=f'https://pubs.usgs.gov/periodicals/mcs2025/mcs2025-{key}.pdf',
                        credit='U.S. Geological Survey, Mineral Commodity Summaries 2025',
                        reuse_terms='U.S. public-domain USGS-authored mineral statistics', reuse_url=USGS_TERMS,
                        source_sha256=pins[key], view='layout')
    for key, (split, group, category, url, credit, reuse, terms) in GUIDES.items():
        yield key, dict(split=split, document_group=group, document_type=category, url=url, credit=credit,
                        reuse_terms=reuse, reuse_url=terms, source_sha256=pins[key], view='plain')


YEAR = re.compile(r'20\d{2}e?')
NUMBER = re.compile(r'(?:[<>≤≥]\s*)?[-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?')
SECTION = re.compile(r'(.+?):\s*(?:[0-9]{1,2}|e)?$')


def table_label(text):
    text = re.sub(r'(?<=,)\d{1,2}(?=\s)', '', text.strip())
    return re.sub(r'(?<=[a-z)])\d{1,2}$', '', text)


def mineral_rows(source, pages):
    """Read only rows whose printed values align with all five year headings."""
    text = pages[0]
    lines = list(re.finditer(r'[^\n]+', text))
    start = next((i for i, line in enumerate(lines) if 'Salient Statistics' in line.group()), None)
    if start is None:
        raise ValueError(f"No core statistics table in {source['pdf']}")
    header = list(SPAN.finditer(lines[start].group()))[1:]
    if [match.group()[:4] for match in header] != [str(year) for year in range(2020, 2025)]:
        raise ValueError(f"Unrecognized year headings in {source['pdf']}")
    commodity = source['key'].replace('-', ' ')
    sections = []
    by_question = defaultdict(list)
    for index, match in enumerate(lines[start + 1:start + 25], start + 1):
        line = match.group()
        if re.match(r'\s*(?:Recycling|Import Sources|Tariff|Events|Depletion Allowance|Government Stockpile)\s*:', line):
            break
        indent = len(line) - len(line.lstrip())
        while sections and sections[-1][0] >= indent:
            sections.pop()
        if heading := SECTION.fullmatch(line.strip()):
            sections.append((indent, table_label(heading[1])))
            continue
        cells = list(SPAN.finditer(line))
        if len(cells) != 6:
            continue
        label = table_label(cells[0].group())
        if label.endswith(('e,', '*')) or not re.match(r'[A-Za-z]', label) or len(label.split()) > 12:
            continue
        if not all(abs(cell.end() - head.end()) <= 5 or abs(cell.start() - head.start()) <= 4
                   for cell, head in zip(cells[1:], header)):
            continue
        end = match.end()
        if label.endswith((' per', ' of', ' and', ',')) and index + 1 < len(lines):
            following = lines[index + 1]
            parts = list(SPAN.finditer(following.group()))
            if len(parts) != 1 or parts[0].start() <= indent:
                continue
            label += ' ' + table_label(parts[0].group())
            end = following.end()
        label = ', '.join([section for _, section in sections] + [label])
        start_offset = lines[start].start()
        passage = text[start_offset:end]
        for cell, year in zip(cells[1:], header):
            if not NUMBER.fullmatch(cell.group()):
                continue
            offset = match.start() - start_offset
            span = answer_span(passage, offset + cell.start(), offset + cell.end())
            period = year.group()[:4]
            estimate = ' estimate' if year.group().endswith('e') else ''
            for question in (
                f'What figure is listed for {label} in the {period}{estimate} column of the USGS {commodity} table?',
                f'In the {commodity} summary, what does the {period}{estimate} column report for {label}?',
            ):
                by_question[question].append(example(source, question, 1, passage, start_offset, 'number', 'supported', span=span))
    for candidates in by_question.values():
        if len(candidates) == 1:
            yield candidates[0]


# Physical pages and source wording selected before fitting any model. Only agency-authored text is excerpted.
GUIDE_FACTS = {
    'nara-essential-records': (
        (1, 'NATIONAL ARCHIVES AND RECORDS ADMINISTRATION', 'ESSENTIAL RECORDS GUIDE', 'AUGUST 2018', 'date',
         'What publication month and year appear on the NARA Essential Records Guide?',
         'When does the cover date the Essential Records Guide?'),
        (4, 'The two essential records categories', 'Examples include:',
         'records an organization needs to continue functioning or to reconstitute after an emergency', 'definition',
         'How does the NARA guide define emergency operating records?',
         'What qualifies a record as an emergency operating record in the NARA guide?'),
        (4, '2) Legal and Financial Rights Records', 'Much of this information is likely to be CUI.',
         'records needed to protect the legal and financial rights of the Government and of the individuals directly affected by its activities', 'definition',
         'What does the NARA guide mean by legal and financial rights records?',
         'How are legal and financial rights records defined in the guide?'),
        (8, 'Agencies need to develop instructions', 'These instructions must be included in the agency’s Continuity Plan and Essential Records Plan.',
         'Continuity Plan and Essential Records Plan', 'condition',
         'Where must agencies put the instructions for moving essential records to an alternate site?',
         'Which two plans are required to include the record transfer instructions?'),
        (17, 'SECTION 7 – TRAINING', 'are to receive appropriate training.',
         'All agency employees and contractors assigned responsibilities in the Essential Records Program', 'condition',
         'Who must receive training in the Essential Records Program according to the NARA guide?',
         'Which staff and contractors does the guide say must be trained in the Essential Records Program?'),
        (17, 'Training will focus', 'copies of the agency’s essential records.',
         'identification, inventorying, protection, storage, and updating', 'condition',
         'What activities should the NARA essential-records training focus on?',
         'Which methods does the NARA guide say to teach for keeping essential records?'),
    ),
    'census-tools-guide': (
        (1, 'Census Bureau and its Statistics in Schools', 'that students can use to access data.',
         'Statistics in Schools (SIS)', 'name',
         'What is the name of the Census Bureau program offering these data tools to students?',
         'Which Census Bureau program is named at the beginning of the teachers’ data tools guide?'),
        (1, 'State Facts for Students Best for', 'data about kids their age.', '8-to-14 year-olds', 'number',
         'What age range does the guide give for kids using State Facts for Students?',
         'How old are the users described in the State Facts for Students section?'),
        (2, 'QuickFacts QuickFacts is best', 'statistics such as age, sex, race and ethnicity, and education.',
         'sixth grade and up', 'number',
         'What grade range does the teachers’ guide recommend for QuickFacts?',
         'Which students does the guide say QuickFacts is best for?'),
        (2, 'Facts are available for the nation', 'with populations of 5,000 or greater.', '5,000 or greater', 'number',
         'What is the minimum town population for inclusion in QuickFacts?',
         'How many residents must a city or town have to be included in QuickFacts according to the guide?'),
        (2, 'Census Business Builder Best for', 'ZIP code, and tract levels.',
         'state, metro, county, city, ZIP code, and tract levels', 'definition',
         'What geographic levels does the guide list for Census Business Builder?',
         'At which geographic levels can Census Business Builder supply data?'),
        (2, 'Also included are the four top key', 'employment rates—along with other data charts',
         'population, median household income, poverty rates and employment rates', 'definition',
         'Which four key statistics are included in the Data.census.gov visualization profiles?',
         'What four headline statistics does the guide list for the Data.census.gov area profiles?'),
    ),
    'usgs-maine-elevation': (
        (1, 'U.S. Department of the Interior', 'November 2023', 'November 2023', 'date',
         'When was the USGS fact sheet on Maine’s 3D Elevation Program published?',
         'What issue date is printed on the Maine elevation fact sheet?'),
        (1, 'Map of Maine showing status', 'as of August 2022.', 'August 2022', 'date',
         'As of what date does the map show Maine’s baseline lidar coverage?',
         'What month and year does the USGS coverage map for Maine represent?'),
        (1, 'availability of lidar data would result', 'annually to the State.', 'at least $4.7 million', 'amount',
         'What minimum annual benefit would the availability of lidar data bring to Maine, according to the estimate?',
         'What annual dollar benefit does the Maine lidar fact sheet present as a lower-bound estimate?'),
        (2, '3DEP lidar data provide coverage', 'see table 1).', 'two points per square meter', 'number',
         'What minimum point density does the Maine fact sheet give for 3DEP lidar?',
         'At least how many points per square meter does the fact sheet say 3DEP lidar covers?'),
        (2, '3DEP lidar data provide coverage', 'see table 1).', 'not to exceed 10 centimeters', 'number',
         'What vertical error limit does the Maine elevation fact sheet state?',
         'How large can the vertical error be for 3DEP lidar under the stated limit?'),
        (2, 'In response to growing needs', 'and 3D point clouds.', 'bare-earth digital elevation models and 3D point clouds', 'definition',
         'Which two products make up the planned national elevation baseline?',
         'What two kinds of elevation data are named in the description of the national baseline?'),
    ),
}

GUIDE_MISSING = {
    'nara-essential-records': (
        (8, 'How much does the guide budget for printing an Essential Records Packet?', ('printing budget', 'print allowance')),
        (17, 'What is the enrollment fee for the Essential Records Program training?', ('enrollment fee', 'training fee')),
    ),
    'census-tools-guide': (
        (2, 'What monthly subscription fee does the teachers’ guide list for QuickFacts?', ('subscription fee', 'monthly charge')),
        (1, 'What account activation code does the teachers’ guide supply for State Facts for Students?', ('activation code', 'sign-up code')),
    ),
    'usgs-maine-elevation': (
        (1, 'What subscription fee does the fact sheet list for downloading Maine’s elevation data?', ('subscription fee', 'download charge')),
        (2, 'Which aircraft model did the Maine lidar collection use?', ('aircraft model', 'aircraft type')),
    ),
}


def guide_rows(source, pages):
    key = source['key']
    for i, (page, first, last, answer, kind, *questions) in enumerate(GUIDE_FACTS[key]):
        text = pages[page - 1]
        start = text.index(first)
        end = text.index(last, start) + len(last)
        passage = text[start:end]
        answer_start = passage.index(answer)
        span = answer_span(passage, answer_start, answer_start + len(answer))
        positives = [example(source, question, page, passage, start, kind, 'supported', span=span)
                     for question in questions]
        yield from positives
        if i == 3:
            other_page = 17 if key == 'nara-essential-records' else 1
            other = pages[other_page - 1]
            if not contains_phrase(other, answer):
                yield example(source, questions[0], other_page, other, 0, kind, 'misleading_passage',
                              positive_id=positives[0]['id'])
    for page, question, terms in GUIDE_MISSING[key]:
        yield example(source, question, page, pages[page - 1], 0, 'identifier' if 'code' in question else 'amount',
                      'missing_information', absence_terms=list(terms))
