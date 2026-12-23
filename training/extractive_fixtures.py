"""Original PDF families for the extractive dataset. Related variants share a split."""
from datetime import date, timedelta
from io import BytesIO
from random import Random

from pypdf import PdfReader, PdfWriter

from tests.pdf_fixture import make_pdf, make_positioned_pdf


# Family, split and the wording used in the two records are chosen before any questions exist.
# Each measurement gives its printed unit; conditions give two distinct source statements.
FAMILIES = (
    ('report', 'train', 'orchard', 'Orchard yield report', 'harvest tally', 'trial tally',
     'name:field lead;date:tally date;number:crates weighed:crates;amount:haulage cost;condition:resampling rule',
     'only when the original scale ticket is damaged|only after a supervisor signs a variance', 'irrigation cost;soil pH;tractor fuel volume'),
    ('report', 'train', 'gallery', 'Gallery attendance report', 'weekend count', 'preview count',
     'name:count coordinator;date:attendance date;number:guests counted:people;amount:ticket receipts;condition:count correction rule',
     'only when both door counters agree|only if a duplicate ticket is confirmed', 'average visit duration;cloakroom receipts;membership renewals'),
    ('report', 'train', 'drainage', 'Drainage site report', 'east reach survey', 'west reach survey',
     'name:survey lead;date:walkover date;number:channel length:meters;number:sample depth:cm;condition:reinspection rule',
     'if debris blocks the north outlet|if fresh erosion appears below the marker', 'peak flow rate;bridge clearance;sampling permit number'),
    ('report', 'validation', 'tree', 'Street tree survey report', 'central block tally', 'riverside tally',
     'name:surveyor;date:survey date;number:trees inspected:trees;amount:inspection cost;condition:recount instruction',
     'when the block boundary changes|when a duplicate tree tag is discovered', 'average trunk diameter;watering contractor;soil moisture reading'),
    ('report', 'test', 'beacon', 'Beacon endurance report', 'cold chamber run', 'ambient chamber run',
     'name:test observer;date:run date;number:run duration:hours;number:starting charge:percent;condition:restart instruction',
     'only after the chamber returns to its initial setting|only once a second observer checks the log', 'cell chemistry;charging current;radio output power'),
    ('invoice', 'train', 'print', 'Print shop invoice', 'cover printing', 'insert printing',
     'name:billing contact;date:invoice date;amount:line amount;amount:delivery charge;number:copy quantity:copies',
     '', 'tax registration number;print finish;credit note date'),
    ('invoice', 'train', 'fleet', 'Fleet service invoice', 'alignment service', 'inspection service',
     'name:service contact;date:service date;amount:labour total;amount:parts total;number:service duration:hours',
     '', 'vehicle mileage;parts warranty period;engine serial number'),
    ('invoice', 'train', 'stage', 'Stage equipment hire invoice', 'lighting rental', 'sound rental',
     'name:hire coordinator;date:hire start date;amount:security deposit;amount:hire fee;number:rental duration:days',
     '', 'return depot address;replacement value;equipment serial number'),
    ('invoice', 'validation', 'cloth', 'Theatre costume invoice', 'wardrobe alterations', 'wardrobe repairs',
     'name:account liaison;date:billing date;amount:fitting charge;amount:materials charge;number:garments processed:garments',
     '', 'fabric origin;tax exemption code;pickup location'),
    ('invoice', 'test', 'exhibit', 'Exhibit crate invoice', 'outbound packing', 'inbound unpacking',
     'name:dispatch contact;date:charge date;amount:handling fee;amount:crate rental charge;number:crates handled:crates',
     '', 'carrier tracking number;crate insurance rate;delivery address'),
    ('policy', 'train', 'studio', 'Studio access policy', 'evening access rule', 'daytime access rule',
     'name:access approver;date:effective date;number:booking lead time:days;definition:supervised session;condition:exception rule',
     'only if a technician remains in the building|only when a second keyholder is present', 'visitor parking fee;lighting replacement budget;fire panel model'),
    ('policy', 'train', 'lending', 'Media lending policy', 'archive loan rule', 'circulating loan rule',
     'name:loan reviewer;date:revision date;number:standard loan period:days;definition:restricted copy;condition:renewal rule',
     'only if no reservation is queued|only after the borrower confirms the return slot', 'replacement disc brand;projector hire rate;courier route'),
    ('policy', 'train', 'maker', 'Workshop reservation policy', 'shared bench rule', 'private bench rule',
     'name:booking reviewer;date:policy start date;number:reservation limit:hours;definition:joint booking;condition:refund rule',
     'only when a substitute slot cannot be offered|only after the original slot is released', 'bench material grade;tool sharpening fee;room ceiling height'),
    ('policy', 'validation', 'community', 'Community room policy', 'club booking rule', 'public booking rule',
     'name:rooms officer;date:application opening date;number:notice requirement:days;definition:recurring request;condition:cancellation exception',
     'when the organiser can document a venue closure|when a building inspection prevents entry', 'chair rental amount;accessible entrance code;projector cable length'),
    ('policy', 'test', 'excess', 'Surplus supplies policy', 'internal transfer rule', 'donation rule',
     'name:release reviewer;date:revision approval date;number:hold period:days;definition:reserved stock;condition:release exception',
     'only after the receiving office acknowledges the transfer|only if a signed allocation is on file', 'pallet destination code;stock purchase tax;courier pickup cost'),
    ('form', 'train', 'garden', 'Garden plot request form', 'original application', 'amended application',
     'name:plot applicant;date:submission date;number:plot width:meters;amount:application fee;identifier:request code',
     '', 'applicant passport number;hose length;soil supplier name'),
    ('form', 'train', 'class', 'Classroom visit form', 'morning visit application', 'afternoon visit application',
     'name:group organiser;date:requested visit date;number:party size:people;amount:requested budget;identifier:visit reference',
     '', 'vehicle plate number;meal allergy count;visitor email address'),
    ('form', 'train', 'tools', 'Tool checkout form', 'issue record', 'return record',
     'name:assigned custodian;date:checkout date;number:items counted:items;amount:recorded deposit;identifier:checkout reference',
     '', 'borrower phone number;battery replacement price;manufacturer address'),
    ('form', 'validation', 'meter', 'Utility meter reading form', 'initial reading', 'repeat reading',
     'name:reader;date:reading date;number:meter reading:kWh;amount:inspection charge;identifier:meter tag',
     '', 'installation permit;customer bank reference;meter manufacturer'),
    ('form', 'test', 'oral', 'Oral history accession form', 'submitted intake', 'revised intake',
     'name:accession clerk;date:intake date;number:recording duration:minutes;identifier:accession number;condition:catalogue restriction',
     'release only after the signed deed is filed|release only after a two-person catalogue review', 'narrator home address;microphone model;transcription rate'),
    ('manual', 'train', 'frame', 'Picture frame jig manual', 'square setting', 'narrow setting',
     'name:setup reviewer;date:edition date;number:fence offset:mm;definition:reference edge;condition:alignment trigger',
     'if the witness marks no longer match|after the fence is moved to another slot', 'blade supplier;workbench load rating;fastener price'),
    ('manual', 'train', 'lens', 'Lightbox inspection manual', 'colour check mode', 'contrast check mode',
     'name:setup author;date:manual issue date;number:warmup duration:minutes;definition:control patch;condition:repeat instruction',
     'after the diffuser has been replaced|if the comparison panel has moved', 'sensor serial number;ceiling mount type;maximum cable length'),
    ('manual', 'train', 'weave', 'Table loom setup manual', 'plain weave setup', 'sample weave setup',
     'name:instruction reviewer;date:issue date;number:warp width:cm;definition:guide thread;condition:tension check trigger',
     'if the thread slips out of the outer guide|after a fresh roll is fitted', 'loom shipping weight;thread purchase date;replacement reed price'),
    ('manual', 'validation', 'board', 'Display board setup manual', 'wall display configuration', 'floor display configuration',
     'name:configuration reviewer;date:edition release date;number:panel spacing:mm;definition:alignment strip;condition:reset instruction',
     'only when the two markers overlap|only if the corner indicator is visible', 'paint colour code;panel manufacturer;shipping carton size'),
    ('manual', 'test', 'rain', 'Rain logger field manual', 'roof installation', 'courtyard installation',
     'name:manual reviewer;date:edition date;number:reading interval:minutes;definition:reference catch;condition:repeat check condition',
     'after a mount has been moved|if a leaf covers the reference mark', 'sensor firmware version;solar panel wattage;replacement funnel price'),
    ('table', 'train', 'wood', 'Wood stock measurement table', 'north rack', 'south rack',
     'number:average board width:mm;number:total board length:meters;number:stock mass:kg;date:inventory date;amount:stock valuation',
     '', 'water absorption rate;maximum shelf load;warehouse floor area'),
    ('table', 'train', 'seed', 'Seed lot comparison table', 'primary seed lot', 'reserve seed lot',
     'number:packets counted:packets;number:sample mass:grams;number:observed germination:percent;date:pack date;identifier:lot label',
     '', 'seed supplier address;storage humidity;postal parcel code'),
    ('table', 'train', 'tile', 'Tile job dimensions table', 'entrance zone', 'annex zone',
     'number:laid area:square meters;number:spare tiles:tiles;number:edge length:meters;amount:labour allocation;date:measurement date',
     '', 'grout colour;subfloor depth;tax rate on materials'),
    ('table', 'validation', 'paper', 'Paper sample comparison table', 'matte paper sample', 'gloss paper sample',
     'number:sheet thickness:microns;number:page yield:pages;amount:estimated cost;date:sample date;identifier:sample code',
     '', 'recycled share;coating supplier;packaging weight'),
    ('table', 'test', 'pump', 'Pump station readings table', 'inlet shift', 'outlet shift',
     'number:recorded flow:liters per minute;number:water level:cm;number:reading interval:minutes;date:reading date;identifier:station reference',
     '', 'pipe wall thickness;filter replacement date;motor purchase price'),
)

FIRST = ('Mira', 'Lena', 'Dario', 'Nina', 'Samir', 'Elin', 'Ivo', 'Tessa', 'Ravi', 'Nora', 'Ari', 'Dana')
LAST = ('Asterfell', 'Brightmere', 'Clayfern', 'Dawnbrook', 'Emberwell', 'Foxmead', 'Glenmarsh', 'Hollowreed', 'Juniperley', 'Kestrelford')
DEFINITIONS = {
    'supervised session': ('a studio session attended by a designated technician', 'a studio session with a keyholder assigned to the door'),
    'restricted copy': ('a recording that can leave only in a sealed case', 'a recording released only for a classroom screening'),
    'joint booking': ('a bench reservation shared by two named applicants', 'a reservation entered by one team for two adjacent benches'),
    'recurring request': ('a request for the same room on several named dates', 'one application covering every session in a club series'),
    'reserved stock': ('supplies already allocated to a receiving office', 'supplies set aside for a named recipient pending collection'),
    'reference edge': ('the edge of the jig placed against the fence', 'the marked edge facing the front stop'),
    'control patch': ('the grey area on the card used as the first comparison', 'the centre square on the target used to compare contrast'),
    'guide thread': ('the coloured thread beside the first working thread', 'the temporary thread laid across the sample to mark its width'),
    'alignment strip': ('the removable strip used to level the top edges', 'the temporary spacer placed between the feet before final tightening'),
    'reference catch': ('the spare measuring jar placed beside the roof logger', 'the graduated cup placed next to the courtyard collector'),
}


def field_values(field, condition, rng, side, title):
    kind, label, *units = field.split(':')
    if kind == 'name':
        return f'{rng.choice(FIRST)} {rng.choice(LAST)}'
    if kind == 'date':
        value = date(2021, 1, 1) + timedelta(days=rng.randrange(2200))
        return f'{value.day} {value:%b %Y}'
    if kind == 'amount':
        return f'${rng.randint(21, 9624):,}.{rng.choice((0, 15, 25, 50, 75, 95)):02d}'
    if kind == 'identifier':
        return f'{title.split()[0][:4].upper()}-{rng.randrange(10000, 99999)}'
    if kind == 'number':
        return f'{rng.randint(3, 97)} {units[0]}'
    if kind == 'condition':
        return condition.split('|')[side]
    return DEFINITIONS[label][side]


def render_pdf(category, heading, records):
    writer = PdfWriter()
    for section, fields, note in records:
        if category in {'table', 'form', 'invoice'}:
            headers = {'table': ('Metric', 'Recorded reading'), 'form': ('Form field', 'Entered value'),
                       'invoice': ('Billing item', 'As invoiced')}
            left, right = headers[category]
            lines = [[(48, heading)], [(48, section)], [(48, left), (222, right)]]
            lines.extend([(48, label.capitalize()), (222, value)] for label, value in fields)
            lines.append([(48, note)])
            raw, index = make_positioned_pdf(lines), 1
        else:
            separators = {'report': ': ', 'policy': ' - ', 'manual': ' = '}
            lines = [heading, section, *(label.capitalize() + separators[category] + value for label, value in fields), note]
            raw, index = make_pdf('\n'.join(lines)), 0
        writer.add_page(PdfReader(BytesIO(raw)).pages[index])
    with BytesIO() as output:
        writer.write(output)
        return output.getvalue()


def questions(label, kind, section, reference):
    locator = f'the {section} for {reference}'
    lead = {'name': f'Who is listed as the {label} in {locator}?',
            'date': f'What date does {locator} list under {label}?',
            'amount': f'How much does {locator} list for the {label}?',
            'definition': f'What does {label} mean in {locator}?',
            'condition': f'What condition does {locator} specify for the {label}?',
            'identifier': f'What is the {label} in {locator}?',
            'number': f'What does {locator} record for {label}?'}[kind]
    variants = {
        'name': (f'In {locator}, whose name appears by {label}?', f'Which person is named as {label} in {locator}?'),
        'date': (f'Can you find the {label} in {locator}?', f'Which date does {locator} give as the {label}?'),
        'amount': (f'What amount appears next to {label} in {locator}?', f'In {locator}, how much is shown for the {label}?'),
        'definition': (f'How does {locator} define {label}?', f'What definition is given for {label} in {locator}?'),
        'condition': (f'According to {locator}, when does the {label} apply?', f'What restriction does {locator} place on the {label}?'),
        'identifier': (f'Which code is recorded for the {label} in {locator}?', f'What identifier does {locator} show for {label}?'),
        'number': (f'What number is shown under {label} in {locator}?', f'What value and unit does {locator} give for {label}?'),
    }[kind]
    return (lead, *variants)


def fixtures():
    for category, split, group, title, main, comparison, fields, conditions, missing in FAMILIES:
        fields = fields.split(';')
        for number in range(1, 13 if split == 'train' else 11):
            rng = Random(f'extractive-v1-{group}-{number}')
            reference = f'{group.upper()}-{number:03d}'
            heading = f'{title} / {reference}'
            values = [[field_values(field, conditions, rng, side, title) for field in fields] for side in (0, 1)]
            for i, field in enumerate(fields):
                while values[1][i] == values[0][i]:
                    values[1][i] = field_values(field, conditions, rng, 1, title)
            labels = [field.split(':')[1] for field in fields]
            pdf = render_pdf(category, heading, ((main.capitalize(), zip(labels, values[0]), f'{title} authoring sheet.'),
                                                (comparison.capitalize(), zip(labels, values[1]), f'{title} comparison sheet.')))
            yield category, split, group, reference, main, comparison, fields, values, missing.split(';'), pdf
