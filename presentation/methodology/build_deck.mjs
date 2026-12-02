// Reusable Artifact Session callback. Content and notes share one source.
import fs from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import {makeSpeakerNotesParagraphs} from '/Users/alexcismaru/.codex/plugins/cache/openai-primary-runtime/presentations/26.1130.10127/skills/presentations/container_tools/artifact_tool_utils.mjs';
const DIR=fileURLToPath(new URL('.',import.meta.url));
const C={paper:'#F7F5EF',ink:'#163E39',muted:'#52655F',teal:'#007F73',orange:'#AC6337',line:'#D8DFD8',light:'#E4EDE7',white:'#FFFFFF'};
function txt(s,value,x,y,w,h,size=22,color=C.ink,bold=false,name='Body'){
 const e=s.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none'},text:{text:value}});
 e.text.style={fontFamily:'Arial',fontSize:`${size}pt`,color,bold};return e;
}
function box(s,x,y,w,h,fill=C.light){return s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{fill:'none'}});}
function rule(s,x,y,w,color=C.line){box(s,x,y,w,2,color);}
function page(p,record,existing){
 const s=existing??p.slides.add({width:1280,height:720});s.size={width:1280,height:720};s.background.fill=C.paper;
 if(record.layout!=='cover'){
   txt(s,record.title,64,44,1152,72,32,C.ink,true,'Title');
   txt(s,record.number>=16?'Technical backup':'DJ Setlist Studio',64,676,900,25,10,C.muted,false,'Source');
   txt(s,String(record.number),1185,676,40,25,10,C.muted);
 }
 s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:[record.seconds?`Suggested time: ${record.seconds} seconds.`:'Optional technical backup.',record.script,`Presenter cue: ${record.cue}`,...(record.transition?[`Transition: ${record.transition}`]:[])],sources:record.sources});
 return s;
}
function sub(s,value){txt(s,value,64,124,1152,66,18,C.muted,false,'Subtitle');}
function foot(s,value){txt(s,value,64,620,1140,48,10,C.muted,false,'Source');}
function heading(s,value,x,y,w){txt(s,value,x,y,w,48,24,C.ink,true,'Panel heading');}
function row(s,y,label,value,{x=64,w=1152,labelWidth=310,size=22}={}){heading(s,label,x,y,labelWidth);txt(s,value,x+labelWidth+30,y,w-labelWidth-30,83,size,C.muted);}
function chart(s,categories,values,{x=64,y=208,w=1152,h=360,max=1,percent=false,color=C.teal}={}){
 return s.charts.add('bar',{position:{left:x,top:y,width:w,height:h},categories,series:[{name:percent?'Precision@10':max>1?'Recordings':'Macro-genre mAP@10',values:values.map(v=>+v.toPrecision(12)),fill:color}],hasLegend:false,barOptions:{direction:'column',gapWidth:100},chartFill:C.paper,plotAreaFill:C.paper,
 xAxis:{textStyle:{typeface:'Arial',fontSize:24,fill:C.ink},line:{fill:C.line,width:1}},
 yAxis:{min:0,max,numberFormatCode:percent?'0%':max>1?'0':'0.00',textStyle:{typeface:'Arial',fontSize:22,fill:C.muted},majorGridlines:{fill:C.line,width:1}},
 dataLabels:{showValue:true,showLegendKey:false,showCategoryName:false,showSeriesName:false,showPercent:false,position:'outEnd',numberFormatCode:percent?'0.0%':max>1?'0':'0.000',textStyle:{typeface:'Arial',fontSize:26,bold:true,fill:C.ink}}});
}
function table(s,values,widths,{x=64,y=205,h=350,size=20}={}){
 const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:widths.reduce((a,b)=>a+b,0),height:h,columnWidths:widths,values});
 t.borders.assign({fill:C.line,width:1});
 for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++){
  const cell=t.getCell(r,c);cell.fill=r===0?C.ink:C.paper;
  cell.text.style={fontFamily:'Arial',fontSize:`${size}pt`,color:r===0?C.white:C.ink,bold:r===0};
  if(c>0&&values.slice(1).every(row=>/^\d+(?:\.\d+)?$/.test(String(row[c]))))cell.text.alignment='right';
 }
 return t;
}
function stage(s,x,y,n,title,body,w=250){txt(s,n,x,y,w,70,42,C.orange,true);heading(s,title,x,y+89,w);txt(s,body,x,y+151,w,135,21,C.muted);}

export default async function build({presentation:p,input}){
 const data=JSON.parse(await fs.readFile(DIR+'content.json','utf8'));
 const records=data.slides.slice(input.start,input.end);
 for(const r of records){
  if(p.slides.items.length>r.number)throw new Error('Refuse to duplicate an authored batch');
  const existing=r.number===1&&p.slides.items.length===1&&p.slides.getItem(0).shapes.items.length===0?p.slides.getItem(0):undefined;
  const s=page(p,r,existing);
  switch(r.layout){
   case 'cover':
    s.background.fill=C.ink;
    txt(s,'DJ Setlist Studio',72,64,1136,48,23,C.white,false,'Subtitle');
    txt(s,r.title,72,188,1136,245,56,C.white,true,'Title');
    txt(s,'Methodology and model evaluation',76,460,1100,54,25,'#BFD5CA');
    txt(s,'Alexandru Cismaru',76,580,1100,44,21,C.white);
    const date=txt(s,'December 2026',76,630,1100,38,16,'#BFD5CA');date.text.style={fontFamily:"Arial",fontSize:"16pt",color:"#BFD5CA",italic:true};
    break;
   case 'question':
    sub(s,'Retrieve related recordings using the sound of a short excerpt');
    stage(s,64,236,'01','Audio excerpt','A real recording\nUp to 30 seconds',300);
    stage(s,465,236,'02','Representation','A fixed-length vector\nfrom audio patterns',300);
    stage(s,866,236,'03','Ranked songs','Compare vectors\nwith cosine similarity',340);
    rule(s,381,368,54,C.teal);rule(s,782,368,54,C.teal);
    foot(s,'Artist, title, release year, supplied BPM and key remain metadata, rather than encoder inputs');break;
   case 'data':
    sub(s,'Initial pilot: 1,000 excerpts, 125 assigned to each genre family');
    txt(s,'732 artist credits',64,200,500,50,22,C.orange,true);
    txt(s,'222 fresh audit excerpts',650,200,560,50,22,C.teal,true);
    chart(s,r.genres,r.counts,{x:64,w:1152,y:250,h:350,max:160});
    foot(s,'Music4All research mirrors. Original source years 1933–2019. Compressed-source excerpts in WAV containers');break;
   case 'splits':
    sub(s,'Pin source versions, verify hashes, decode audio and reject unusable clips');
    [['800','Training','Fit features and learn\nrepresentations'],['105','Old validation','Earlier selection\nDescriptive in new study'],['95','Original test','First pilot only\nArchived afterwards']].forEach(([n,a,b],i)=>{
      const x=64+i*400;txt(s,n,x,226,350,92,56,i===2?C.orange:C.teal,true);heading(s,a,x,331,350);txt(s,b,x,394,350,120,22,C.muted);
    });
    box(s,64,548,1152,57,C.light);txt(s,'Fresh audit: 222 new excerpts after ID, audio-hash and artist-credit exclusions',78,557,1124,44,19,C.ink);
    foot(s,'Artist aliases, covers and near-duplicates remain partly unresolved. Fresh country queries: 12, other genres: 30 each');break;
   case 'features':
    sub(s,'A signal-processing baseline helps test whether neural models add value');
    row(s,219,'Timbre','Log-mel energy and MFCC summaries');
    row(s,316,'Pitch content','Chroma summaries');
    row(s,413,'Rhythm and texture','Periodicity, spectral statistics and variation');
    txt(s,'232 audio values',64,535,680,65,31,C.teal,true);txt(s,'Standardize using training rows only',670,543,548,65,20,C.muted);
    foot(s,'Source metadata does not enter this feature vector. Feature code: research/audio_ml.py');break;
   case 'contrastive':
    sub(s,'Use two independent five-second views of each training recording');
    box(s,64,228,275,115);box(s,64,420,275,115);heading(s,'Crop A',84,243,237);txt(s,'Gain and quiet noise',84,298,237,44,17,C.muted);heading(s,'Crop B',84,435,237);txt(s,'Gain and quiet noise',84,490,237,44,17,C.muted);
    box(s,439,285,350,200,C.ink);txt(s,'Shared waveform CNN',460,310,308,76,25,C.white,true);txt(s,'128-D embedding\n64-D projection head',460,398,308,86,21,C.white);
    rule(s,339,302,100,C.teal);rule(s,339,478,100,C.teal);rule(s,789,385,72,C.teal);
    heading(s,'Contrastive objective',891,245,325);txt(s,'Bring same-recording views closer relative to other batch songs',891,318,325,205,23,C.muted);
    foot(s,'No genre labels in the contrastive loss. Genre-based validation selects checkpoints. Different songs can be false negatives');break;
   case 'context':
    sub(s,'Test temporal context and guidance from a frozen external model');
    heading(s,'Contextual waveform model',64,226,540);txt(s,'Dilated residual layers\nMean and variation pooling',64,299,540,135,24,C.muted);txt(s,'0.30 s to 4.14 s',64,470,540,76,37,C.teal,true);
    heading(s,'Teacher-trained student',682,226,534);txt(s,'Contrastive objective plus\nalignment with frozen PANNs',682,299,534,135,24,C.muted);txt(s,'External supervision',682,482,534,76,29,C.orange,true);
    foot(s,'Receptive field is theoretical before global pooling. Context variants each use one seed, the original CNN uses three');break;
   case 'encoders':
    sub(s,'Keep released encoder weights frozen during this comparison');
    table(s,[['Encoder','Pretraining','Representation tested'],['PANNs Cnn6 / Cnn10','AudioSet labels','General audio embeddings'],['Official CLMR','Waveform contrastive','SampleCNN embeddings'],['MERT-v1-95M','Masked prediction','Four fixed layer poolings']],[330,390,432],{h:324,size:19});
    txt(s,'Known overlap control',64,558,400,45,20,C.orange,true);txt(s,'Exclude MERT-v0-public, which trained on Music4All',456,558,760,50,20,C.muted);
    foot(s,'External pretraining overlap remains unknown. Sources: PANNs, CLMR and MERT papers, with pinned weight/code hashes');break;
   case 'selection':
    sub(s,'Compare 28 configurations using three artist-group folds of the 800 training songs');
    stage(s,64,230,'01','Fit within each fold','Refit every scaler, mean\nand projection',320);
    stage(s,466,230,'02','Freeze candidates','Save chosen audio model\nand supervised control',320);
    stage(s,868,230,'03','Open the fresh audit','222 queries against\none 800-song gallery',340);
    rule(s,391,364,45,C.teal);rule(s,793,364,45,C.teal);
    foot(s,'Old validation is descriptive only. Original test stays excluded. No further tuning after the fresh audit');break;
   case 'metrics':
    sub(s,'All models retrieve from the same 800-song training gallery');
    heading(s,'Precision@10',64,222,540);txt(s,'Share of the first ten results\nwith the assigned genre family',64,281,550,99,23,C.muted);
    r.example.forEach((v,i)=>{box(s,64+i*51,405,42,56,v?C.teal:'#DCE1DC');const label=txt(s,String(i+1),64+i*51,417,42,31,12,v?C.white:C.muted);label.text.alignment='center';label.text.insets=0;});
    txt(s,'Worked example: 4 / 10 = 40%',64,486,550,68,24,C.ink,true);
    heading(s,'Macro-genre mAP@10',705,222,511);txt(s,'Reward relevant songs appearing earlier\n\nAverage within each genre, then\ngive the eight genres equal weight',705,281,511,260,23,C.muted);
    foot(s,'Assigned genre relevance is a proxy for musical similarity. Multi-label family overlap is a separate secondary metric');break;
   case 'results':{
    sub(s,'Fresh audit: 222 new queries, with equal genre weight in the main score');
    const values=r.result_keys.map(k=>data.metrics.fresh_audit[k].macro_map_at_10);
    chart(s,['Previous hybrid','New audio blend','Genre-trained LDA'],values,{w:760,y:218,h:360,max:.45});
    txt(s,'+0.040',896,220,310,83,44,C.teal,true);txt(s,'absolute macro mAP@10 gain\n95% interval: +0.020 to +0.063',896,307,320,112,18,C.muted);
    heading(s,'Precision@10',896,451,310);txt(s,'39.5% to 44.0%',896,511,310,75,26,C.ink,true);
    foot(s,'LDA explicitly uses training genres. Standalone centered Cnn10 and the preselected blend are effectively tied on this audit');break;}
   case 'genre_results':{
    sub(s,'Fresh-query mAP@10, using the same 800-song gallery');
    const names={'country':'Country','electronic':'Electronic','hip-hop':'Hip-hop','jazz':'Jazz','metal':'Metal','pop':'Pop','rnb-soul':'R&B/soul','rock':'Rock'};
    table(s,[['Genre','Previous hybrid','New audio blend'],...r.genre_order.map(g=>[names[g],data.metrics.fresh_audit.improved.per_genre[g].ap_at_10.toFixed(3),data.metrics.fresh_audit.unsupervised.per_genre[g].ap_at_10.toFixed(3)])],[270,270,270],{h:414,y:198,size:18});
    heading(s,'Uneven difficulty',917,233,300);txt(s,'Pop and R&B remain weak under this proxy',917,298,300,143,24,C.muted);txt(s,'Country: only 12 queries',917,499,300,76,21,C.orange,true);
    foot(s,'Other genre groups have 30 queries each. Improvements by genre are descriptive, without separate uncertainty claims');break;}
   case 'demo':
    sub(s,'Saved representations make library search fast and keep audio on the laptop');
    row(s,217,'Select a song','Play the query and compare nearby recordings');
    row(s,325,'Switch models','New audio blend, previous hybrid and genre-trained control');
    row(s,433,'Try a local file','Infer a representation without retraining');
    txt(s,'127.0.0.1:8879',64,550,530,58,28,C.teal,true);txt(s,'905-song demo library',663,554,553,58,23,C.muted);
    foot(s,'Benchmark gallery: 800 songs. New audio cosine blend: 75% Cnn10, 12.5% original Cnn6, 12.5% handcrafted features');break;
   case 'limits':
    sub(s,'Higher genre retrieval does not establish that listeners prefer the recommendations');
    row(s,218,'Evaluation labels','Broad, noisy and overlapping source genre families');
    row(s,318,'Independence','Unknown external pretraining overlap and unresolved aliases');
    row(s,418,'Next evidence','Blind listening judgments and a different-source cohort');
    txt(s,'0 completed listener ratings',64,546,1152,59,30,C.orange,true);
    foot(s,'The fresh audit is consumed. Further model tuning requires a newly separated evaluation cohort');break;
   case 'closing':
    sub(s,'An inspectable data-science project with a working local demonstration');
    txt(s,'Checked real audio',64,226,1152,68,34,C.ink,true);txt(s,'Recorded provenance and artist-aware evaluation splits',64,304,1152,73,24,C.muted);
    txt(s,'A measured retrieval improvement',64,410,1152,68,34,C.teal,true);txt(s,'Stronger representations, meaningful controls and explicit limitations',64,489,1152,87,24,C.muted);
    foot(s,'Reproducible notebook and source code: github.com/1alexcis/dj-setlist-studio');break;
   case 'training_backup':
    sub(s,'Original waveform CNN configuration');
    table(s,[['Setting','Value'],['Encoder / projection dimensions','128 / 64'],['Training crops / evaluation crops','Two 5-second views / three spaced views'],['Epochs / batch size','30 / 32'],['Optimizer / learning rate','AdamW / 0.0003'],['Weight decay / temperature','0.0001 / 0.2']],[526,626],{h:370,size:20});
    foot(s,'Official CLMR uses 59,049 samples at 22.05kHz. MERT uses 5-second 24kHz crops. PANNs uses 5-second 32kHz crops');break;
   case 'cv_backup':{
    sub(s,'Mean fold macro-genre mAP@10, selecting only within the original training set');
    const cv=data.cv;const keys=['current','panns6_native_centered','panns10_centered','clmr_centered','mert_layer6_centered','fusion_music_0.75','supervised_lda','supervised_nca'];
    const names=['Current hybrid','PANNs Cnn6, centered','PANNs Cnn10, centered','CLMR, centered','MERT layer 6, centered','Selected 75% music blend','PCA32 + genre-trained LDA','PCA32 + genre-trained NCA'];
    table(s,[['Configuration','Training CV score'],...keys.map((k,i)=>[names[i],cv[k].macro_map_at_10.toFixed(3)])],[832,320],{h:408,y:197,size:18});
    foot(s,'Centering and PCA fit within each training fold. This table is model-selection evidence, rather than an unbiased final score');break;}
   case 'history_backup':
    sub(s,'Different cohorts answer different questions');
    table(s,[['Stage','Queries','Role'],['Original pilot test','95','First evaluation after checkpoint selection'],['Earlier development','105','Repeated tuning, descriptive afterwards'],['Grouped training CV','800 across folds','Choose among fixed configurations'],['Fresh audit','222','Check frozen choices, then consume cohort']],[355,190,607],{h:352,size:19});
    foot(s,'Keep the stage label with every score. The searchable demo library has a separate 905-song scope');break;
   case 'references':
    row(s,213,'Dataset','Music4All creators and pinned research mirrors');
    row(s,316,'Method references','SimCLR, CLMR, PANNs and MERT');
    row(s,419,'Project evidence','Executed lab notebook, code, manifests and saved reports');
    txt(s,'github.com/1alexcis/dj-setlist-studio',64,548,1152,60,26,C.teal,true);
    foot(s,'Direct links and exact source paths appear in the speaker notes and separate speaker guide');break;
  }
 }
 return {slideCount:p.slides.items.length,built:records.map(r=>r.number)};
}
