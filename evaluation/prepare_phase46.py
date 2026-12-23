"""Freeze annotated public PDFs before the Phase 46 model is fitted."""
import argparse
from collections import Counter
import json
from pathlib import Path

from training.extractive_dataset import contains_phrase, digest, source_pages, write_jsonl
from training.prepare_span_comparison import labeled, local_excerpt

SOURCES = {
    'compost': ('epa-backyard-composting', 'https://www3.epa.gov/recyclecity/pdf/compost-guide.pdf',
                'U.S. Environmental Protection Agency', 'https://archive.epa.gov/climatechange/kids/resources/tips.html',
                '6161318836c22258805c4f4223212fd911730b82ac0ef88d1593acfcd1a608d3'),
    'landsat9': ('usgs-landsat9-fact-sheet', 'https://pubs.usgs.gov/fs/2019/3008/fs20193008.pdf',
                 'U.S. Geological Survey', 'https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits',
                 'd4ac4b2d7c2439ef2df79dcb03f01092d2b0bbd722f0e1c169ec8755b9e027d5'),
}
FACTS = {
    'compost': (
        (2,'Add your brown and green materials','three parts browns to one part greens',
         'What ratio of browns to greens does the guide recommend?', 'How much brown material should the pile have for each part of greens?'),
        (2,'under 10 inches of compost material','10 inches',
         'How deep should the fruit and vegetable waste be buried?', 'How many inches of compost material belong above the fruit scraps?'),
        (1,'yard waste make up 20-30%', '20-30%',
         'What share of the waste stream is food scraps and yard waste?', 'What percentage of waste consists of food scraps and yard waste?'),
        (2,'stimulates',None,None,None),
        (2,'material at the bottom is dark and rich','dark and rich in color',
         'What color should the material at the bottom have when it is ready?', 'How does the guide describe the color of ready compost?'),
        (1,'dry, shady, or partly shady spot','dry, shady, or partly shady spot near a water source',
         'What type of spot should I select for a compost pile?', 'What kind of site does the guide recommend for the pile or bin?'),
        (2,'Ammonia smell Too much nitrogen','Too much nitrogen',
         'What causes an ammonia smell in a compost pile according to the guide?', 'What does the troubleshooting chart list as the cause of an ammonia smell?'),
        (2,'because it may still contain vegetable','vegetable and grass seeds',
         'What can remain in compost that makes it unsuitable as houseplant potting soil?', 'Which seeds explain the warning about using compost for houseplants?'),
    ),
    'landsat9': (
        (1,'Launch date: September 27, 2021','September 27, 2021',
         'When did Landsat 9 launch?', 'What launch date is given in the Landsat 9 quick facts?'),
        (1,'at an altitude of 438 miles','438 miles (705 kilometers)',
         'What altitude does Landsat 9 orbit at?', 'How high is the Landsat 9 orbit?'),
        (1,'images the Earth every 16 days','16 days',
         'How often does Landsat 9 image the Earth?', 'What is the imaging repeat interval for Landsat 9?'),
        (1,'in an 8-day offset with Landsat 8','8-day offset',
         'How is Landsat 9 timed relative to Landsat 8?', 'What offset separates the Landsat 9 and Landsat 8 imaging schedules?'),
        (2,'have a 5-year mission design life','5-year mission design life',
         'What is the mission design life of the Landsat 9 instruments?', 'How long were the OLI and TIRS missions designed to last?'),
        (2,'but are resampled to 30 meters','30 meters',
         'To what resolution are Landsat 9 thermal bands resampled?', 'What is the output resolution after thermal-band resampling?'),
        (2,'Center at no charge','at no charge',
         'How much does it cost to download Landsat 9 data products?', 'What fee is charged to download Landsat 9 products from USGS?'),
    ),
}
ABSENT = {
    'compost': ((1,'What retail price does the guide give for a closed-top compost bin?',('retail price','purchase price')),
                (2,'What exact nitrogen percentage does the guide list for coffee grounds?',('nitrogen percentage','percent nitrogen')),
                (2,'What brand of pitchfork does the guide recommend?',('brand of pitchfork','pitchfork brand'))),
    'landsat9': ((1,'What serial number does the sheet list for the Landsat 9 spacecraft?',('serial number',)),
                 (1,'What spacecraft construction budget does the sheet report?',('construction budget','development cost')),
                 (2,'What telemetry frequency in MHz is given for Landsat 9?',('MHz','telemetry frequency'))),
}
DISTRACTORS = {
    'compost': ((1,'yard waste make up 20-30%'),(1,'at least three feet wide')),
    'landsat9': ((2,'Both OLI and TIRS'),(2,'at 100 meters resolution')),
}


def freeze(cache, output):
    past = json.loads(Path('training_data/phase41_qa/sources.json').read_text(encoding='utf-8'))
    other = json.loads(Path('training_data/phase44_fresh/manifest.json').read_text(encoding='utf-8'))['sources']
    used = {row['document_id'] for row in past+other}
    output.mkdir(parents=True,exist_ok=False)
    sources,rows=[],[]
    for key,(group,url,credit,reuse,sha) in SOURCES.items():
        path=cache/(key+'.pdf')
        if digest(path)!=sha or sha in used:
            raise ValueError(f'Unpinned or previously used PDF: {key}')
        pages=source_pages(path,'plain')
        source=dict(document_id=sha,document_group=group,document_type='report',split='test',view='plain',
                    origin='public_pdf',path=path.as_posix(),url=url,credit=credit,reuse_url=reuse,
                    reuse_terms='U.S. federal agency-authored text; photos and third-party material excluded')
        sources.append(source)
        for index,(page,marker,answer,*qs) in enumerate(FACTS[key]):
            if not answer:
                continue
            excerpt,offset=local_excerpt(pages[page-1],marker,before=85,after=130)
            positives=[labeled(source,q,pages[page-1],page,excerpt,offset,answer,'supported') for q in qs]
            rows.extend(positives)
            if index<len(DISTRACTORS[key]):
                n,near=DISTRACTORS[key][index]
                passage,start=local_excerpt(pages[n-1],near,before=18,after=75)
                if contains_phrase(passage,answer):
                    raise ValueError('The misleading passage contains the answer.')
                rows.append(labeled(source,qs[0],pages[n-1],n,passage,start,None,'misleading_passage',
                                    positive_id=positives[0]['id']))
        for page,question,terms in ABSENT[key]:
            if any(contains_phrase(text,term) for text in pages for term in terms):
                raise ValueError(f'Absence check failed: {question}')
            passage,start=local_excerpt(pages[page-1],pages[page-1][:70],after=310)
            rows.append(labeled(source,question,pages[page-1],page,passage,start,None,'missing_information',
                                absence_terms=list(terms)))
    write_jsonl(output/'test.jsonl',rows)
    manifest=dict(sources=sources,test_sha256=digest(output/'test.jsonl'),counts=dict(Counter(r['case'] for r in rows)))
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(manifest['counts'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    freeze(args.cache,args.output)

