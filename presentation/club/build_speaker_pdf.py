"""Club rehearsal guide: intuition in the main script, details in backups."""
import json
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,KeepTogether,PageBreak

DIR=Path(__file__).resolve().parent
data=json.loads((DIR/'content.json').read_text())
OUT=DIR/'output';OUT.mkdir(exist_ok=True)
pdfmetrics.registerFont(TTFont('Arial','/System/Library/Fonts/Supplemental/Arial.ttf'))
pdfmetrics.registerFont(TTFont('Arial-Bold','/System/Library/Fonts/Supplemental/Arial Bold.ttf'))
pdfmetrics.registerFontFamily('Arial',normal='Arial',bold='Arial-Bold',italic='Arial',boldItalic='Arial-Bold')
INK=colors.HexColor('#163E39');TEAL=colors.HexColor('#007F73');MUTED=colors.HexColor('#52655F')
styles={
 'title':ParagraphStyle('title',fontName='Arial-Bold',fontSize=27,leading=32,textColor=INK,spaceAfter=16),
 'heading':ParagraphStyle('heading',fontName='Arial-Bold',fontSize=16,leading=20,textColor=INK,spaceAfter=8),
 'sub':ParagraphStyle('sub',fontName='Arial-Bold',fontSize=12,leading=16,textColor=TEAL,spaceBefore=10,spaceAfter=6),
 'body':ParagraphStyle('body',fontName='Arial',fontSize=11.5,leading=16,textColor=INK,spaceAfter=9),
 'small':ParagraphStyle('small',fontName='Arial',fontSize=10,leading=14,textColor=MUTED,spaceAfter=8),
}
def clean(t):
    for ch in ['–','—','‑']:t=t.replace(ch,'-')
    return escape(t).replace('\n','<br/>')
def P(t,style='body'):return Paragraph(clean(t),styles[style])
def L(label,t):return Paragraph('<b>'+escape(label)+'</b> '+clean(t),styles['small'])
def footer(c,d):
    c.saveState();c.setStrokeColor(colors.HexColor('#D8DFD8'));c.line(48,44,A4[0]-48,44)
    c.setFont('Arial',9);c.setFillColor(MUTED);c.drawString(48,28,'DJ Setlist Studio - UCLA club speaker guide');c.drawRightString(A4[0]-48,28,str(d.page));c.restoreState()
story=[P('What should play next?','title'),P('A clear, concise talk for your UCLA club','heading'),P('Alexandru Cismaru, December 2026. About 7-8 minutes including a short demo. Slides 1-10 form the talk. Slides 11-14 are optional technical backups. Timings are rehearsal estimates.','small'),
P('Your story in one sentence','sub'),P('I turn short music clips into numerical representations, compare several ways to learn those representations, and check whether the recommendations improve on new songs.'),
P('Three explanations to rehearse','sub'),
L('Embedding:', 'An address on a sound map. The picture is a cartoon, while the actual model uses hundreds of numbers.'),
L('Contrastive learning:', 'Recognize a friend across two different photos. For music, encourage two sections of the same recording to agree, while recognizing that the analogy has limits.'),
L('Evaluation:', 'Keep the fresh exam separate from the practice. Choose the settings before looking at the fresh results.'),
P('Numbers to remember','sub'),P('1,000 original excerpts. 800 train our small models. 222 new excerpts check the improvements. Pretrained encoders learned from larger external collections.'),
P('The first ten results share the assigned genre 39.5% of the time for the previous model, 44.0% for the new audio blend, and 47.7% for the genre-trained control. These are genre matches, not listener approval.','small'),
P('Before you present','sub'),P('Launch Start Sound Lab.command, open http://127.0.0.1:8879/, refresh, and check your speakers. Prepare one familiar song. Play only short examples. Keep the demo near one minute and skip troubleshooting if sound fails.'),
P('If you only have five minutes','sub'),P('Use slides 1, 3-5, 7-8 and 10. Skip the demo and optional detail. Explain the sound-map analogy, acknowledge the small pilot, and define what the result counts.','small')]
for start in range(0,10,2):
    story.append(PageBreak())
    for j,s in enumerate(data['slides'][start:start+2]):
        if j:story.append(Spacer(1,20))
        block=[P(f"Slide {s['number']}: {s['title'].replace(chr(10),' ')}",'heading'),P(f"Suggested time: {s['seconds']} seconds",'small'),P(s['say'])]
        if s['analogy']:block.append(L('Analogy:',s['analogy']))
        block.append(L('Transition:',s['transition']))
        story.append(KeepTogether(block))
for start in (10,12):
    story.append(PageBreak())
    for j,s in enumerate(data['slides'][start:start+2]):
        if j:story.append(Spacer(1,20))
        story.append(KeepTogether([P(f"Slide {s['number']}: {s['title']}",'heading'),P('Optional technical backup','small'),P(s['say']),L('More detail:',s['depth'])]))
for start in (0,5):
    story += [PageBreak(),P('Questions people may ask','title')]
    for q,a in data['questions'][start:start+5]:story += [P(q,'sub'),P(a)]
story += [Spacer(1,12),P('Evidence and full notes','sub'),P('The editable SPEAKER_GUIDE.md includes the optional technical explanation and sources for every slide. The PowerPoint also includes those explanations and source links in native speaker notes. All performance figures come from the saved project experiments.','small')]
SimpleDocTemplate(str(OUT/'ucla-club-speaker-guide.pdf'),pagesize=A4,leftMargin=48,rightMargin=48,topMargin=48,bottomMargin=62,title='DJ Setlist Studio - UCLA Club Speaker Guide',author='Alexandru Cismaru').build(story,onFirstPage=footer,onLaterPages=footer)
print(OUT/'ucla-club-speaker-guide.pdf')
