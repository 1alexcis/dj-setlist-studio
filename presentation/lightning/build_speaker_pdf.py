import json
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,PageBreak,KeepTogether

DIR=Path(__file__).resolve().parent
data=json.loads((DIR/'content.json').read_text());OUT=DIR/'output';OUT.mkdir(exist_ok=True)
pdfmetrics.registerFont(TTFont('Arial','/System/Library/Fonts/Supplemental/Arial.ttf'))
pdfmetrics.registerFont(TTFont('Arial-Bold','/System/Library/Fonts/Supplemental/Arial Bold.ttf'))
pdfmetrics.registerFontFamily('Arial',normal='Arial',bold='Arial-Bold',italic='Arial',boldItalic='Arial-Bold')
INK=colors.HexColor('#163E39');MUTED=colors.HexColor('#52655F');TEAL=colors.HexColor('#007F73')
styles={
 'title':ParagraphStyle('title',fontName='Arial-Bold',fontSize=22,leading=26,textColor=INK,spaceAfter=9),
 'heading':ParagraphStyle('heading',fontName='Arial-Bold',fontSize=12,leading=16,textColor=TEAL,spaceBefore=9,spaceAfter=5),
 'body':ParagraphStyle('body',fontName='Arial',fontSize=10.5,leading=14.5,textColor=INK,spaceAfter=7),
 'small':ParagraphStyle('small',fontName='Arial',fontSize=9,leading=12.5,textColor=MUTED,spaceAfter=7),
}
def P(t,kind='body'):
    t=t.replace('–','-').replace('—','-')
    return Paragraph(escape(t).replace('\n','<br/>' ),styles[kind])
def foot(c,d):
    c.saveState();c.setStrokeColor(colors.HexColor('#D8DFD8'));c.line(45,40,A4[0]-45,40);c.setFont('Arial',9);c.setFillColor(MUTED);c.drawString(45,25,'DJ Setlist Studio - three-minute presentation');c.drawRightString(A4[0]-45,25,str(d.page));c.restoreState()
story=[P('Three-minute talk, with demo','title'),P('Target finish: 2:25. This includes a 45-second demo and leaves 35 seconds before the three-minute cap. Rehearse with a timer. The timings below are targets, not a measured delivery.','small')]
for s in data['slides'][:5]:
    block=[P(f"{s['window']}  /  Slide {s['number']}: {s['title'].replace(chr(10),' ')}",'heading'),P(s['say'])]
    if s['kind']=='demo':block.append(P('Play about five seconds of query audio and five seconds of a recommendation. Stop each player manually. Use the remaining time to switch models, ask the question and return to the slides.','small'))
    story.append(KeepTogether(block))
story += [PageBreak(),P('Prepare the demo before the timer starts','title'),
P('1. Launch Start Sound Lab.command. Open http://127.0.0.1:8879/ and refresh.'),
P('2. Select one familiar library song and leave it ready. Check your speakers. Keep the browser beside the slides.'),
P('3. Use library inference, which is cached. Avoid uploading a file or searching during the timed talk.'),
P('Your 45-second demo','heading'),
P('0-5 seconds: introduce the prepared query.\n5-10: play five seconds of the query.\n10-15: stop it and select one recommendation.\n15-20: play five seconds of that recommendation.\n20-30: stop audio and switch models to show the ranking change.\n30-45: ask whether the songs belong together, then return to the final slide.'),
P('If time is running short','heading'),
P('Skip the model switch. Keep one query and one recommendation. Aim to leave the demo by 2:10 and finish by 2:25. The final 35 seconds are a buffer, not extra planned material.'),
P('If audio fails','heading'),
P('Say: “The saved results are shown here; the listening test is still the next step.” Return to the final slide. Do not troubleshoot during a three-minute slot.'),
P('Keep the claims precise','heading'),
P('The small models trained on 800 clips, not all 1,000. Pretrained encoders already learned from larger external collections. The 39.5% and 44.0% values count genre matches in the first ten recommendations, not listener approval.'),
P('For questions afterwards','heading'),
P('Slides 6-9 contain model settings, data separation, metric definitions and model comparisons. They are hidden from the normal slideshow. Do not present them during the three-minute slot. Full scripts and evidence links are in the PowerPoint notes and SPEAKER_GUIDE.md.','small')]
SimpleDocTemplate(str(OUT/'three-minute-speaker-card.pdf'),pagesize=A4,leftMargin=45,rightMargin=45,topMargin=40,bottomMargin=52,title='DJ Setlist Studio - Three-Minute Speaker Card',author='Alexandru Cismaru').build(story,onFirstPage=foot,onLaterPages=foot)
print(OUT/'three-minute-speaker-card.pdf')
