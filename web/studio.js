"use strict";
const $ = id => document.getElementById(id);
const icons = {
  help:"M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 4 3c-1 .5-1 1-1 2m0 3h.01",
  upload:"M12 16V3M7 8l5-5 5 5M4 14v5q0 2 2 2h12q2 0 2-2v-5",
  download:"M12 3v13m-5-5 5 5 5-5M4 16v3q0 2 2 2h12q2 0 2-2v-3",
  refresh:"M20 10a8 8 0 0 0-14-4L3 9m0-5v5h5m-4 5a8 8 0 0 0 14 4l3-3m0 5v-5h-5",
  reset:"M3 4v6h6M4 9a9 9 0 1 1 1 9",
  compare:"M9 7l-5 5 5 5m6-10 5 5-5 5",
  image:"M3 5q0-2 2-2h14q2 0 2 2v14q0 2-2 2H5q-2 0-2-2ZM3 17l5-5 4 4 4-5 5 6M9 8a1 1 0 1 1-2 0 1 1 0 1 1 2 0",
  expand:"M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5",
  play:"M6 4v16l13-8Z",pause:"M8 5v14m8-14v14",
  settings:"M3 7h4m4 0h10M3 17h10m4 0h4M11 7a2 2 0 1 1-4 0 2 2 0 1 1 4 0M17 17a2 2 0 1 1-4 0 2 2 0 1 1 4 0",
  box:"M9 3H4q-1 0-1 1v5m0 6v5q0 1 1 1h5m6 0h5q1 0 1-1v-5m0-6V4q0-1-1-1h-5M8 8h8v8H8Z",
  code:"M7 6l-6 6 6 6m10-12 6 6-6 6M14 4l-4 16",close:"M6 6l12 12M18 6 6 18",
  shield:"M12 2l9 4v6q-1 7-9 10-8-3-9-10V6ZM8 12l3 3 5-6"
};
function icon(name){
  return '<svg aria-hidden="true" viewBox="0 0 24 24" stroke="currentColor" fill="none" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="'+icons[name]+'"/></svg>';
}
document.querySelectorAll('[data-icon]').forEach(el=>el.insertAdjacentHTML('afterbegin',icon(el.dataset.icon)));
const samples = [['01-street','红色风衣'],['02-formal','坐姿正装'],['03-harajuku','原宿街拍'],['04-sport','运动走秀']];
const stages = ['原图','目标检测','人物掩码','语义分割','叠加结果'];
const types = {person:['人物','#24b8ee'],tie:['领带','#f6b836'],backpack:['背包','#fa994f'],handbag:['手提包','#fa77b6'],umbrella:['雨伞','#a08aee'],suitcase:['行李箱','#f47766']};
const canvas=$('result'), ctx=canvas.getContext('2d'), source=$('source');
let current, step=4, compare=true, split=30, selected=null, playing, busy=false;
let info, mask, layer, boxes=[], ready=-1;
const threshold=()=>Number($('score').value)/100;
const visible=()=>boxes.filter(d=>d.score>=threshold());
function button(parent,label,click){
  const el=document.createElement('button');
  el.innerHTML=label;
  el.onclick=click;
  $(parent).append(el);
  return el;
}
samples.forEach(([key,label])=>button('samples','<img src="/'+key+'.jpg" alt="">'+label,()=>load({key,name:key+'.jpg'})));
stages.forEach((label,i)=>button('tabs','<small>0'+(i+1)+'</small>'+label,()=>{
  stop();compare=false;selected=null;updateList();setStep(i);
}));

function fit(){
  if(!canvas.width)return;
  const scale=Math.min($('stage').clientWidth/canvas.width,$('stage').clientHeight/canvas.height);
  $('photo').style.width=canvas.width*scale+'px';
  $('photo').style.height=canvas.height*scale+'px';
}
new ResizeObserver(fit).observe($('stage'));
function setSplit(n){
  split=Math.max(0,Math.min(100,n));
  $('photo').style.setProperty('--split',split+'%');
  $('curtain').setAttribute('aria-valuenow',Math.round(split));
  $('leftLabel').hidden=split<18;
  $('rightLabel').hidden=split>77;
}
function divider(){
  const enabled=step!==0&&compare;
  $('photo').classList.toggle('solo',!enabled);
  $('compare').disabled=!step||ready<1;
  $('compare').setAttribute('aria-pressed',enabled);
  $('rightLabel').textContent=stages[step];
}
$('compare').onclick=()=>{compare=!compare;divider();explain()};
$('curtain').onpointerdown=e=>e.currentTarget.setPointerCapture(e.pointerId);
$('curtain').onpointermove=e=>{
  if(!e.currentTarget.hasPointerCapture(e.pointerId))return;
  const r=$('photo').getBoundingClientRect();
  setSplit(100*(e.clientX-r.left)/r.width);
};
$('curtain').onkeydown=e=>{
  if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();setSplit(split+(e.key==='ArrowLeft'?-3:3))}
};
$('expand').onclick=()=>document.fullscreenElement?document.exitFullscreen():document.querySelector('.viewer').requestFullscreen();
document.onfullscreenchange=()=>{$('expand').title=document.fullscreenElement?'退出全屏':'放大查看';fit()};

function drawBox(d){
  const [x,y,r,b]=d.box_xyxy,[name,color]=types[d.class];
  const u=Math.max(0.18,Math.min(canvas.width,canvas.height)/800);
  ctx.lineWidth=(selected===d?5:3)*u;
  ctx.strokeStyle=color;
  ctx.strokeRect(x,y,r-x,b-y);
  const text=name+' '+d.score.toFixed(2);
  ctx.font='600 '+(18*u)+'px "Microsoft YaHei UI", sans-serif';
  const w=ctx.measureText(text).width+22*u,h=31*u;
  const tx=Math.max(0,Math.min(canvas.width-w,x)),ty=y>=h?y-h:y;
  ctx.fillStyle=color;
  ctx.fillRect(tx,ty,w,h);
  ctx.textBaseline='middle';
  ctx.fillStyle='#09212c';
  ctx.fillText(text,tx+11*u,ty+h/2);
}
function draw(){
  if(ready<0)return;
  ctx.drawImage(step===2?mask:source,0,0);
  if(step>=3){
    ctx.globalAlpha=Number($('opacity').value)/100;
    ctx.drawImage(layer,0,0);
    ctx.globalAlpha=1;
  }
  if(step===1||step===4){
    if(selected)drawBox(selected);
    else visible().reverse().forEach(drawBox);
  }
  divider();
}
function explain(){
  const [w,h]=[canvas.width,canvas.height],time=info?.seconds;
  const count=info?.segmentation_classes_px.person||0;
  const total=time?(time.detection+time.segmentation).toFixed(3):'—';
  const n=visible().length;
  const descriptions=[
    '校正照片方向，转换为 RGB 图像。'+(current?.resize||'')+'同一张 '+w+' × '+h+' 像素的图片分别送入检测与分割模型。',
    'Faster R-CNN 定位人物和配饰。当前阈值为 '+threshold().toFixed(2)+'，保留 '+n+' 个框。重复框可能指向同一个人。检测用时 '+(time?.detection??current?.seconds??'—')+' 秒。',
    'DeepLabV3 为每个像素预测类别。白色表示人物，共 '+count.toLocaleString()+' 个像素，黑色表示其他区域。分割用时 '+time?.segmentation+' 秒。',
    '将人物掩码映射回原图，用半透明绿色标出衣着、皮肤和头发。模型把它们归入同一个人物类别，无法单独提取某件衣服。',
    '将检测框与人物掩码对齐，两条分支共用时 '+total+' 秒。'+(compare?'拖动分隔线对比原图，点击明细可单独查看目标。':'点击检测明细，可查看每个框的位置和框内人物像素占比。')
  ];
  $('step').textContent='0'+(step+1)+' / 05';
  $('caption').textContent=['读取图片','定位目标','提取人物轮廓','标注人物区域','合并解析结果'][step];
  $('description').textContent=descriptions[step];
  if(selected&&ready===4&&(step===1||step===4)){
    const [x,y,r,b]=selected.box_xyxy;
    const width=r-x+1,height=b-y+1;
    const rgba=layer.getContext('2d').getImageData(x,y,width,height).data;
    let pixels=0;
    for(let i=3;i<rgba.length;i+=4)if(rgba[i])pixels++;
    $('caption').textContent=types[selected.class][0]+' · 单框详情';
    $('description').textContent='左上角 ('+x+', '+y+')，右下角 ('+r+', '+b+')。框内 '+(width*height).toLocaleString()+
      ' 个像素中有 '+pixels.toLocaleString()+' 个属于人物掩码，占 '+(100*pixels/(width*height)).toFixed(2)+'%。再次点击该行可取消聚焦。';
  }
}
function setStep(index){
  step=index;
  [...$('tabs').children].forEach((b,i)=>{
    b.disabled=i>ready;
    b.classList.toggle('active',i===index);
    b.setAttribute('aria-pressed',i===index);
  });
  draw();explain();
}
function updateList(){
  const filtered=visible(),people=filtered.filter(d=>d.class==='person').length;
  if(!filtered.includes(selected))selected=null;
  $('people').textContent=ready>=1?people:'—';
  $('items').textContent=ready>=1?filtered.length-people:'—';
  $('coverage').innerHTML=info?info.person_mask_percent.toFixed(2)+'<small>%</small>':'—';
  $('count').textContent=ready>=1?filtered.length:'—';
  const list=$('list'), seen={};
  list.replaceChildren();
  if(!filtered.length)list.innerHTML='<p>'+(ready<1?'等待检测结果…':boxes.length?'没有达到当前阈值的目标，请调低阈值。':'未检出达到 0.50 阈值的人物或配饰。')+'</p>';
  for(const d of filtered){
    const [name,color]=types[d.class];
    seen[name]=(seen[name]||0)+1;
    const b=button('list','<b></b>'+name+' '+String(seen[name]).padStart(2,'0')+'<em></em><span>'+d.score.toFixed(3)+'</span>',()=>{
      stop();selected=selected===d?null:d;
      if(selected)compare=false;
      setStep(step===4?4:1);
      [...list.children].forEach(el=>el.classList.toggle('selected',el===b&&!!selected));
    });
    b.classList.toggle('selected',selected===d);
    b.title='点击聚焦或取消 · 坐标 '+d.box_xyxy.join(', ');
    b.style.setProperty('--c',color);
    b.style.setProperty('--w',100*d.score+'%');
  }
}
function params(){
  $('threshold').textContent=threshold().toFixed(2);
  $('alpha').textContent=$('opacity').value+'%';
  for(const id of ['score','opacity']){
    const el=$(id);
    el.style.setProperty('--at',100*(el.value-el.min)/(el.max-el.min)+'%');
  }
}
function reset(){
  $('score').value=50;$('opacity').value=38;
  selected=null;compare=current?.key==='03-harajuku';setSplit(compare?30:50);params();
}
$('reset').onclick=()=>{stop();reset();updateList();setStep(4)};
$('score').oninput=()=>{stop();selected=null;params();updateList();setStep(step===4?4:1)};
$('opacity').oninput=()=>{stop();params();setStep(step===4?4:3)};
function stop(){
  clearInterval(playing);playing=null;$('play').innerHTML=icon('play')+'逐步演示';
}
$('play').onclick=()=>{
  if(playing){stop();return}
  selected=null;updateList();compare=false;setSplit(50);setStep(0);
  $('play').innerHTML=icon('pause')+'暂停演示';
  playing=setInterval(()=>{setStep(step+1);if(step===4)stop()},3600);
};

async function input(url,original){
  source.src=url;
  await source.decode();
  canvas.width=source.naturalWidth;canvas.height=source.naturalHeight;
  const title=document.createElement('b');
  title.textContent=current.name;
  $('name').innerHTML=icon('image');$('name').append(title);
  $('size').textContent=canvas.width+' × '+canvas.height+' px';
  current.resize=original&&original[0]!==canvas.width?'原图 '+original.join(' × ')+' 已等比缩小。':'';
  $('photo').style.visibility='visible';ready=0;fit();setStep(0);
}
async function finish(url,data){
  mask=new Image();mask.src=url;await mask.decode();
  layer=document.createElement('canvas');
  layer.width=canvas.width;layer.height=canvas.height;
  const c=layer.getContext('2d');
  c.drawImage(mask,0,0);
  const pixels=c.getImageData(0,0,canvas.width,canvas.height);
  for(let i=0;i<pixels.data.length;i+=4){
    pixels.data[i+3]=pixels.data[i];pixels.data[i]=30;pixels.data[i+1]=199;pixels.data[i+2]=147;
  }
  c.putImageData(pixels,0,0);
  info={...data,input:current.name};boxes=info.detections;
  ready=4;selected=null;updateList();setStep(4);
}
async function eventLine(msg){
  switch(msg.event){
    case 'input':
      await input(msg.image,msg.original);
      $('progress').textContent=msg.loading?'正在加载模型，首次运行可能需要下载权重…':'正在准备图片…';break;
    case 'detecting':$('progress').textContent='Faster R-CNN 正在定位人物与配饰…';break;
    case 'detected':
      boxes=msg.boxes;current.seconds=msg.seconds;ready=1;updateList();setStep(1);
      $('progress').textContent='检测完成，DeepLabV3 正在分割人物…';break;
    case 'done':
      await finish(msg.mask,msg.summary);break;
    case 'error':throw Error(msg.message);
  }
}
async function infer(blob){
  const response=await fetch('/analyze',{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:blob});
  if(response.status===409)throw Error('另一个窗口正在解析图片，请稍后重试。');
  if(!response.ok)throw Error('图片提交失败，请检查图片大小和本地服务。');
  const reader=response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer='';
  while(true){
    const {value,done}=await reader.read();
    if(done)break;
    const lines=(buffer+value).split('\n');
    buffer=lines.pop();
    for(const line of lines)if(line)await eventLine(JSON.parse(line));
  }
  if(ready!==4)throw Error('解析中断，请重新解析。');
}
function error(message){
  $('error').textContent=message;
  $('error').hidden=false;
}
function controls(){
  for(const id of ['run','reset','score','opacity','play','save','json'])$(id).disabled=busy||(!info&&id!=='run');
  $('upload').disabled=busy;
  [...$('samples').children].forEach((b,i)=>{
    b.disabled=busy;b.classList.toggle('active',samples[i][0]===current.key);
  });
  $('progress').hidden=!busy;
}
async function load(next,live=false){
  if(busy)return;
  busy=true;stop();current=next;reset();ready=-1;boxes=[];info=null;
  $('error').hidden=true;$('badge').textContent='解析中';
  $('progress').textContent='正在读取图片…';$('name').textContent='';$('size').textContent='';
  $('photo').style.visibility='hidden';
  $('photo').classList.add('solo');
  $('compare').disabled=true;
  $('caption').textContent='读取图片';$('step').textContent='01 / 05';$('description').textContent='检查图像格式与尺寸';
  [...$('tabs').children].forEach(b=>b.disabled=true);
  controls();updateList();
  try{
    if(live){
      const file=current.file||await (await fetch('/'+current.name)).blob();
      await infer(file);
    }else{
      await input('/'+current.name);
      const data=await (await fetch('/'+current.key+'.json')).json();
      await finish('/'+current.key+'.png',data);
    }
    $('badge').textContent=live?'实时推理完成':'样例记录';
  }catch(e){
    error(e instanceof TypeError?'无法连接工作台，请检查本地服务是否正在运行。':e.message);
    $('badge').textContent='解析失败';
    $('description').textContent='请检查图片或重新选择示例。';
    $('list').innerHTML='<p>未完成解析</p>';
  }finally{
    busy=false;controls();
  }
}
function upload(file){
  if(!file||busy)return;
  if(!file.size||file.size>20*1024*1024){error('请选择非空且不超过 20 MB 的图片。');return}
  load({name:file.name,file},true);
}
$('upload').onclick=()=>$('file').click();
$('file').onchange=e=>{upload(e.target.files[0]);e.target.value=''};
$('run').onclick=()=>load(current,true);
window.ondragover=e=>{e.preventDefault();if(!busy)$('drop').hidden=false};
window.ondragleave=e=>{if(!e.relatedTarget)$('drop').hidden=true};
window.ondrop=e=>{e.preventDefault();$('drop').hidden=true;upload(e.dataTransfer.files[0])};
document.addEventListener('paste',e=>{
  const file=e.clipboardData?.files[0];
  if(file){e.preventDefault();upload(file)}
});
$('help').onclick=()=>$('guide').showModal();
$('close').onclick=()=>$('guide').close();

function download(blob,suffix){
  const a=document.createElement('a');
  a.href=URL.createObjectURL(blob);a.download=current.name.replace(/\.[^.]+$/,'')+'-'+suffix;
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),10000);
}
$('save').onclick=()=>{
  stop();
  const suffix=stages[step]+(selected&&(step===1||step===4)?'-聚焦':'')+'.png';
  canvas.toBlob(blob=>download(blob,suffix));
};
$('json').onclick=()=>{
  const record={...info,score_threshold:threshold(),detections:visible(),mask_opacity:Number($('opacity').value)/100};
  download(new Blob([JSON.stringify(record,null,2)],{type:'application/json'}),'summary.json');
};
load({key:samples[2][0],name:samples[2][0]+'.jpg'});
