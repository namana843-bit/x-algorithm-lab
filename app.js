const W_KEY='xlab-weights',L_KEY='xlab-log';
const defaults={likes:1,replies:5,reposts:3,bookmarks:2};
const weights=Object.assign({},defaults,JSON.parse(localStorage.getItem(W_KEY)||'{}'));
const $=id=>document.getElementById(id);
function scoreDraft(t,media,link){
  const words=t.trim().split(/\s+/).filter(Boolean).length,first=t.trim().split('\n')[0]||'';
  const checks=[
    [first.length>0&&first.length<=100,'Hook: first line is short (100 characters or fewer)',20],
    [/\?/.test(t),'Invites replies (contains a question)',15],
    [media,'Includes an image or video',15],
    [!link,'No external link in the post body (put it in a reply)',15],
    [words>=8&&words<=60,'Length 8 to 60 words, easy to read fast',15],
    [(t.match(/#\w+/g)||[]).length<=2,'2 or fewer hashtags',10],
    [!/[A-Z]{6,}/.test(t),'No long ALL CAPS runs',10]];
  return {checks,total:t.trim()?checks.reduce((s,c)=>s+(c[0]?c[2]:0),0):0};
}
$('score').onclick=()=>{
  const r=scoreDraft($('draft').value,$('media').checked,$('link').checked);
  $('total').textContent=r.total;$('checks').innerHTML='';
  r.checks.forEach(c=>{const li=document.createElement('li');li.className=c[0]?'ok':'bad';li.textContent=c[1];$('checks').appendChild(li)});
  $('result').hidden=false;
};
function renderWeights(){
  const t=$('weights');t.innerHTML='<tr><th>Signal</th><th>Weight</th></tr>';
  Object.keys(defaults).forEach(k=>{
    const tr=document.createElement('tr');
    tr.innerHTML=`<td>${k}</td><td><input type="number" step="0.5" value="${weights[k]}"></td>`;
    tr.querySelector('input').onchange=e=>{weights[k]=parseFloat(e.target.value)||0;localStorage.setItem(W_KEY,JSON.stringify(weights));renderLog()};
    t.appendChild(tr);});
}
const getLog=()=>JSON.parse(localStorage.getItem(L_KEY)||'[]');
function renderLog(){
  const t=$('log');t.innerHTML='<tr><th>Post</th><th>Impr.</th><th>Weighted eng. / 1k impr.</th></tr>';
  getLog().map(p=>({...p,s:p.imp?(p.lk*weights.likes+p.rp*weights.replies+p.rt*weights.reposts+p.bm*weights.bookmarks)/p.imp*1000:0}))
   .sort((a,b)=>b.s-a.s).forEach(p=>{const tr=document.createElement('tr');
    tr.innerHTML=`<td></td><td>${p.imp}</td><td>${p.s.toFixed(1)}</td>`;tr.firstChild.textContent=p.title;t.appendChild(tr)});
}
$('add').onclick=()=>{
  const n=id=>parseInt($(id).value)||0,log=getLog();
  if(!$('ptitle').value.trim()||!n('imp'))return;
  log.push({title:$('ptitle').value.trim(),imp:n('imp'),lk:n('lk'),rp:n('rp'),rt:n('rt'),bm:n('bm')});
  localStorage.setItem(L_KEY,JSON.stringify(log));['ptitle','imp','lk','rp','rt','bm'].forEach(i=>$(i).value='');renderLog();
};
$('clear').onclick=()=>{localStorage.removeItem(L_KEY);renderLog()};
renderWeights();renderLog();
