"""A 2:25 speaking/demo plan with 35 seconds of room under a three-minute cap."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
DIR=Path(__file__).resolve().parent
club=json.loads((ROOT/'presentation/club/content.json').read_text())
lookup={s['kind']:s for s in club['slides']}
plan=[
 ('cover',10,'0:00–0:10','What should\nplay next?',
  'DJ Setlist Studio finds songs with a related sound from short audio clips. Here is the idea, the result, and a quick demo.'),
 ('map',40,'0:10–0:50','Turn sound into a searchable map',
  'Each clip becomes a list of numbers, called an embedding. Think of it as an address on a sound map: nearby representations help us find related recordings. I trained a small model using two crops of the same song, and compared it with models already trained on much more audio. Our pilot has one thousand clips, with eight hundred training our small models.'),
 ('results',35,'0:50–1:25','The first ten results match the genre more often',
  'On two hundred twenty-two new excerpts, the previous model averaged thirty-nine-point-five percent genre matches in its first ten results. The new audio blend reached forty-four percent. Every method searched the same candidate library. That is a useful improvement in this check, but genre agreement does not prove that listeners will like the recommendations. Let us hear one.'),
 ('demo',45,'1:25–2:10','Do these songs sound related?',
  'Here is the starting clip. Now listen to one recommendation. Switching models changes the ranking. Would you put these in the same set?'),
 ('closing',15,'2:10–2:25','Next: more music and blind listening tests',
  'The prototype runs locally. Next I want more training music and blind listening feedback, to test whether the numerical neighborhoods match what people actually hear.'),
]
slides=[]
for kind,seconds,window,title,say in plan:
    s=dict(lookup[kind]);s.update(number=len(slides)+1,seconds=seconds,window=window,title=title,say=say,transition='');slides.append(s)
for kind in ('network','splits','metrics','models'):
    s=dict(lookup[kind]);s.update(number=len(slides)+1,seconds=0,window='Hidden Q&A backup',hidden=True);slides.append(s)
data={**club,'title':'DJ Setlist Studio: three-minute presentation with demo','main_slides':5,'slides':slides,'planned_seconds':145,'demo_seconds':45,'buffer_seconds':35,'estimated_main_minutes':145/60}
DIR.mkdir(parents=True,exist_ok=True)
(DIR/'content.json').write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
lines=['# Three-minute talk with live demo','',
       '**Plan: 2:25 including a 45-second demo. Leave 35 seconds of buffer before the 3:00 cap.** Timings are rehearsal targets, not a recorded run. Present slides 1–5. Slides 6–9 are hidden technical backups for Q&A.','',
       '**Before the timer starts:** launch Sound Lab, refresh http://127.0.0.1:8879/, choose one familiar library song and leave it selected. Check sound. Keep the browser ready beside the slides. Do not upload a file or search for a song during the talk.','']
for s in slides[:5]:
    lines += [f"## {s['window']} — slide {s['number']}: {s['title'].replace(chr(10),' ')}",'',s['say'],'']
    if s['kind']=='demo':lines += ['**Use the 45 seconds:** 5 seconds to introduce the query; 5 seconds of query audio; 5 seconds to switch players; 5 seconds of recommendation audio; 10 seconds to switch models and point out the ranking; 15 seconds for the audience question and the return to slides. Stop audio manually.','']
lines += ['## Hard stop plan','',
          '- Aim to start the demo by 1:25 and return to slide 5 by 2:10.',
          '- If behind, skip switching models. Play the query and one recommendation only.',
          '- If audio fails, say “The saved results are shown here; the listening test is still the next step,” and close. Do not troubleshoot.',
          '- Finish the closing sentence by 2:25 in rehearsal. The 35-second buffer absorbs pauses, clicks and slower delivery.','',
          '## Hidden technical backups','']
for s in slides[5:]:lines += [f"### Slide {s['number']}: {s['title']}",'',s['say'],'',s['depth'],'']
lines += ['## Evidence','']+['- '+s for s in sorted({x for slide in slides for x in slide['sources']})]+['']
(DIR/'SPEAKER_GUIDE.md').write_text('\n'.join(lines))
print('Five visible slides. Planned 145 seconds: 100 seconds talking + 45-second demo; 35-second buffer.')
