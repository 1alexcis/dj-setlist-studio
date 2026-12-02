"""Print-friendly rehearsal guide generated from the slide/notes source."""

import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, KeepTogether, Table, TableStyle

FOLDER = Path(__file__).resolve().parent
DATA = json.loads((FOLDER/'content.json').read_text())
OUTPUT = FOLDER/'output/pdf'
OUTPUT.mkdir(parents=True,exist_ok=True)
pdfmetrics.registerFont(TTFont('Arial','/System/Library/Fonts/Supplemental/Arial.ttf'))
pdfmetrics.registerFont(TTFont('Arial-Bold','/System/Library/Fonts/Supplemental/Arial Bold.ttf'))
pdfmetrics.registerFontFamily('Arial',normal='Arial',bold='Arial-Bold',italic='Arial',boldItalic='Arial-Bold')
INK = colors.HexColor('#163E39')
MUTED = colors.HexColor('#52655F')
TEAL = colors.HexColor('#007F73')
STYLES = {
 'title':ParagraphStyle('title',fontName='Arial-Bold',fontSize=27,leading=32,textColor=INK,spaceAfter=17),
 'h1':ParagraphStyle('h1',fontName='Arial-Bold',fontSize=17,leading=21,textColor=INK,spaceAfter=10),
 'h2':ParagraphStyle('h2',fontName='Arial-Bold',fontSize=13,leading=17,textColor=TEAL,spaceBefore=9,spaceAfter=6),
 'body':ParagraphStyle('body',fontName='Arial',fontSize=11.5,leading=16.5,textColor=INK,spaceAfter=9),
 'small':ParagraphStyle('small',fontName='Arial',fontSize=10,leading=14,textColor=MUTED,spaceAfter=8),
}


def clean(s):
    for mark in ('–','—','‑'): s=s.replace(mark,'-')
    return escape(s).replace('\n','<br/>')


def para(s,style='body'): return Paragraph(clean(s),STYLES[style])


def markup(label,body): return Paragraph('<b>'+escape(label)+'</b> '+clean(body),STYLES['small'])


def footer(canvas,doc):
    w,h=A4
    canvas.setStrokeColor(colors.HexColor('#D8DFD8'))
    canvas.line(48,45,w-48,45)
    canvas.setFont('Arial',9)
    canvas.setFillColor(MUTED)
    canvas.drawString(48,29,'DJ Setlist Studio | Methodology speaker guide')
    canvas.drawRightString(w-48,29,str(doc.page))


story=[para('Music similarity\nfrom short audio','title'),para('Speaker guide for Alexandru Cismaru','h1'),
       para('December 2026. Main talk: about 12 minutes. Slides 1-15 form the talk. Slides 16-19 are optional backups.','small'),
       para('Rehearse the story','h2'),
       para('Start with the question. Explain the data and the model choices. Define the metrics before showing the result. Finish by distinguishing genre retrieval from human musical similarity.'),
       para('Numbers to remember','h2')]
table=Table([['Model','Macro mAP@10','Precision@10'],['Previous hybrid','0.294','39.5%'],['New audio blend','0.334','44.0%'],['Genre-trained LDA','0.372','47.7%']],colWidths=[218,133,133])
table.setStyle(TableStyle([('FONTNAME',(0,0),(-1,-1),'Arial'),('FONTNAME',(0,0),(-1,0),'Arial-Bold'),('FONTSIZE',(0,0),(-1,-1),11),('BACKGROUND',(0,0),(-1,0),INK),('TEXTCOLOR',(0,0),(-1,0),colors.white),('TEXTCOLOR',(0,1),(-1,-1),INK),('BOTTOMPADDING',(0,0),(-1,-1),11),('TOPPADDING',(0,0),(-1,-1),11),('LINEBELOW',(0,1),(-1,-1),.5,colors.HexColor('#D8DFD8')),('ALIGN',(1,1),(-1,-1),'RIGHT')]))
story += [table,Spacer(1,13),para('The blend gains 13.6% on the main retrieval score. Precision@10 increases 4.4 percentage points. These are different calculations. Neither number measures listener approval.','small'),
          para('Before you start','h2'),
          para('Launch Start Sound Lab.command. Open http://127.0.0.1:8879/ and refresh the page. Check your speakers and have one recognizable song ready. Keep the lab notebook available as a backup. Do not start training during the presentation.'),
          para('If your time gets cut','h2'),
          para('For a suggested 7-minute version, use slides 1-6, 9-11 and 14-15. Skip the live demo or show it briefly. The timings are rehearsal estimates, not a recorded presentation.'),
          para('The deck contains the same speaking script and source links in its native notes. The editable SPEAKER_GUIDE.md in the project folder contains the full evidence links.','small')]
for start in range(0,len(DATA['slides']),2):
    story.append(PageBreak())
    pair=DATA['slides'][start:start+2]
    for i,s in enumerate(pair):
        if i:story.append(Spacer(1,23))
        heading=f"Slide {s['number']}: {s['title'].replace(chr(10),' ')}"
        duration=f"About {s['seconds']} seconds" if s['seconds'] else 'Optional technical backup'
        group=[para(heading,'h1'),para(duration,'small'),para(s['script']),markup('Cue:',s['cue'])]
        if s['transition']:group.append(markup('Transition:',s['transition']))
        story.append(KeepTogether(group))
story += [PageBreak(),para('Live demo sequence','title')]
for title,body in [
    ('1. Start with the query','Select a recognizable library song and play about five seconds.'),
    ('2. Listen to one recommendation','Keep the new audio blend selected and play one short recommendation.'),
    ('3. Compare the models','Switch to the previous selected model, then the genre-trained distance model. Explain that a different list shows different behavior, not proof of human preference.'),
    ('4. State the gallery size','The live demo searches 905 development songs. The quantitative reports use an 800-song training gallery.'),
    ('5. Return to the talk','Return to slide 14. If sound or playback fails, use the saved results and continue. Avoid live troubleshooting.')]:
    story += [para(title,'h2'),para(body)]
story += [para('One-sentence explanation of the final blend','h2'),para('The audio model combines 75% centered PANNs Cnn10 similarity with 12.5% centered original Cnn6 similarity and 12.5% standardized handcrafted-feature similarity.'),
          para('Do not overstate the evidence','h2'),para('The fresh audit supports improvement over the previous hybrid. Standalone centered Cnn10 and the blend are essentially tied. No human listening ratings are complete. Unknown external pretraining overlap limits independence claims.')]
for start in range(0,len(DATA['questions']),4):
    story += [PageBreak(),para('Questions you may get','title')]
    for q,a in DATA['questions'][start:start+4]: story += [para(q,'h2'),para(a)]
story += [PageBreak(),para('Plain-language glossary','title')]
for title,body in [
    ('Embedding','A fixed-length list of numbers representing patterns in the audio.'),
    ('Cosine similarity','A comparison of representation directions. It orders results and is not a probability.'),
    ('Contrastive learning','Training that brings positive pairs together relative to other examples.'),
    ('Frozen encoder','A released model whose weights stay unchanged during this comparison.'),
    ('Cross-validation','Repeatedly fitting on some training groups and checking other training groups to choose settings.'),
    ('Macro-genre mAP@10','A ranking-sensitive genre-retrieval score averaged within genres, then equally across the eight genres.'),
    ('LDA','Linear Discriminant Analysis. Here it learns an audio projection from training genre labels.'),
    ('Bootstrap interval','An estimate of sampling uncertainty from resampling query artist groups. It does not resolve dataset bias or unknown pretraining overlap.')]:story += [para(title,'h2'),para(body)]
doc=SimpleDocTemplate(str(OUTPUT/'methodology-speaker-guide.pdf'),pagesize=A4,rightMargin=48,leftMargin=48,topMargin=48,bottomMargin=64,title='DJ Setlist Studio - Methodology Speaker Guide',author='Alexandru Cismaru')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(OUTPUT/'methodology-speaker-guide.pdf')
