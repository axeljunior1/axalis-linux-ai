const $=s=>document.querySelector(s), el=(tag,text,cls)=>{let e=document.createElement(tag);if(text!=null)e.textContent=text;if(cls)e.className=cls;return e}
const panel=$('#panel'),body=$('#body'),input=$('textarea'),send=$('#send'),thread=$('#thread')
let mode='hybrid',busy=false,local=false,ready=false,records=[],key=sessionStorage.getItem('access')||''
if(location.hash){key=location.hash.slice(1);sessionStorage.setItem('access',key);history.replaceState(null,'','/')}
const title=(m,v)=>m==='pointer'?'Copie V'+v.split('-')[1]:m==='hybrid'?'Hybride V2.1':v.startsWith('neural-3-')?'Neuronal V3 · '+(v.endsWith('micro')?'micro':'petit'):'Neuronal V2'
function button(txt,fn,cls){let b=el('button',txt,cls);b.type='button';b.onclick=fn;return b}
function show(name){$('#heading').textContent=name;body.replaceChildren();if(!panel.open)panel.showModal();panel.scrollTop=0}
$('#dismiss').onclick=()=>panel.close()
panel.onclick=e=>{if(e.target===panel&&e.clientX<panel.getBoundingClientRect().left)panel.close()}
function notice(t){$('#notice').textContent=t}
function update(){send.disabled=busy||!input.value.trim()||!ready;$('#new').disabled=busy;$('#hint').textContent=busy?'Calcul sur le PC…':input.value.length?input.value.length+' / 500':matchMedia('(pointer:coarse)').matches?'500 caractères maximum':'Entrée pour envoyer'}
function choose(m){
 mode=m
 document.querySelectorAll('[data-mode]').forEach(b=>b.setAttribute('aria-pressed',String(m===b.dataset.mode)))
 let msg=m==='pointer'?'Mets les chemins entre guillemets. Vérifie la tâche et les arguments avant de noter la réponse.':m==='neural'?'Modèle expérimental. Vérifie le chemin proposé, il peut être inventé. Ne les exécute pas.':'Décris ta tâche en français. Axalis te propose une commande et l’explique.'
 $('#intro').textContent=msg
 notice(!thread.hidden&&m==='neural'?msg:'')
}
document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>choose(b.dataset.mode))
const cards=[['folder','Comment afficher le chemin du dossier courant ?'],['file','Montre les 7 dernières lignes de « suivi été.log ».'],['drive','Quel espace libre reste sur « / » en unités lisibles ?']]
for(const [id,q] of cards){
 let b=button('',()=>{input.value=q;input.focus();update()},'example')
 b.innerHTML='<svg><use href="#'+id+'"/></svg><svg><use href="#corner"/></svg>'
 b.append(el('span',q));$('#examples').append(b)
}
$('#guide').onclick=()=>{
 show('Guide de prise en main');body.append($('#help').content.cloneNode(true))
 $('#export').onclick=()=>{
 if(!records.length){$('#export').textContent='Aucun essai à exporter';return}
 let a=el('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(records,null,2)],{type:'application/json'}));a.download='axalis-essais.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)
 }}
$('#new').onclick=()=>{
 if(!records.length){input.value='';update();input.focus();return}
 show('Nouvelle discussion')
 body.append(el('p','Les questions et les notes de cet onglet seront effacées. Tu peux les exporter depuis le guide avant de continuer.'),button('Effacer et recommencer',()=>{records=[];thread.replaceChildren();thread.hidden=true;$('#welcome').hidden=false;panel.close();input.value='';choose(mode);update();scrollTo(0,0)},'action'),button('Annuler',()=>panel.close()))
}
$('#mobile').onclick=async()=>{
 show('Connecter un téléphone')
 body.append(el('p','Sur le même Wi-Fi, scanne ce QR code avec l’appareil photo de ton téléphone. Garde le PC allumé.'))
 try{let r=await fetch('/pair');if(!r.ok)throw Error();let d=await r.json();if($('#heading').textContent!=='Connecter un téléphone')return
 let img=el('img');img.src='data:image/png;base64,'+d.qr;img.alt='QR code de connexion privée'
 body.append(img,el('p','Ou saisis cette adresse dans le navigateur du téléphone, puis entre le code ci-dessous.'),el('b',d.url),el('p',d.pin,'code'),el('p','Accès privé valable jusqu’au redémarrage du serveur. Ne partage pas ce code. Utilise uniquement un Wi-Fi de confiance.'))
 }catch{body.append(el('p','Connexion indisponible. Relance le serveur depuis le PC.'))}
}
function connect(){
 show('Connexion au PC')
 let pin=el('input');pin.inputMode='numeric';pin.maxLength=8;pin.placeholder='00000000';pin.setAttribute('aria-label','Code à 8 chiffres')
 let info=el('p','Dans Axalis sur le PC, clique sur Téléphone et recopie le code à 8 chiffres.')
 let join=button('Se connecter',async()=>{
 try{let r=await fetch('/pair',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({pin:pin.value.trim()})})
 if(!r.ok){info.textContent=r.status===429?'Attends une minute avant de réessayer.':'Code incorrect. Consulte le code sur le PC.';return}
 key=(await r.json()).key;sessionStorage.setItem('access',key);panel.close();notice('Connexion établie. Tu peux envoyer ta question.');update()
 }catch{info.textContent='PC inaccessible. Vérifie le Wi-Fi.'}},'action')
 pin.onkeydown=e=>{if(e.key==='Enter')join.click()};body.append(info,pin,join);pin.focus()
}
async function copy(txt,b){
 try{if(navigator.clipboard)await navigator.clipboard.writeText(txt);else{let t=el('textarea');t.value=txt;document.body.append(t);t.select();let ok=document.execCommand('copy');t.remove();if(!ok)throw Error()}
 b.textContent='Copié'}catch{b.textContent='Sélection manuelle'}setTimeout(()=>b.textContent='Copier',2000)
}
function render(a,rec){
 let d=rec.result,meta=el('div',null,'meta')
 meta.innerHTML='<svg><use href="#logo"/></svg>';meta.append(el('span',title(rec.mode,d.version)),el('small',d.ms.toLocaleString('fr-FR')+' ms'))
 a.replaceChildren(meta)
 if(d.kind==='structured'){
  const [cmd,...detail]=d.text.split('\n')
  a.append(el('h3','Commande expérimentale · ne pas exécuter'),el('pre',cmd),el('p',detail.join('\n'),'answer'))
 }else if(d.kind==='answer'){
 let [cmd,...rest]=d.text.split('\n'),pre=el('pre'),b=button('Copier',()=>copy(cmd,b))
 pre.append(el('code',cmd),b);a.append(pre,el('p',rest.join('\n'),'answer'))
 }else{if(d.kind==='clarify')a.append(el('h3','À préciser · reformule la demande complète'))
 if(d.kind==='decline')a.append(el('h3','Demande hors périmètre'))
 if(d.kind==='raw')a.append(el('h3','Sortie brute · chemin à vérifier · ne pas exécuter'));a.append(el('p',d.text,'answer'))}
 let tools=el('div',null,'tools')
 for(let label of ['Correct','Incorrect','À préciser']){
 let b=button(label,()=>{rec.note=rec.note===label?null:label;tools.querySelectorAll('[aria-pressed]').forEach(x=>x.setAttribute('aria-pressed',String(x.textContent===rec.note)))})
 b.setAttribute('aria-pressed','false');tools.append(b)}
 tools.append(button('Comparer ↗',()=>{if(!busy){choose(rec.mode==='hybrid'?'neural':'hybrid');ask(rec.question)}}))
 a.append(tools)
}
async function ask(q){
 if(!q||busy)return
 if(!local&&!key){connect();return}
 let m=mode;busy=true;notice('');$('#welcome').hidden=true;thread.hidden=false
 let bubble=el('div',q,'question'),a=el('article','Axalis réfléchit…');thread.append(bubble,a)
 update();window.scrollTo(0,document.body.scrollHeight)
 try{let r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json','X-Axalis':key},body:JSON.stringify({q,mode:m})})
 if(r.status===401){key='';sessionStorage.removeItem('access');connect();throw Error('Reconnecte ton téléphone.')}
 let d=await r.json();if(!r.ok)throw Error(d.error||'Demande refusée.')
 let rec={question:q,mode:m,result:d,note:null};records.push(rec);render(a,rec)
 }catch(e){a.replaceChildren(el('p',e instanceof TypeError?'Le PC est inaccessible. Vérifie le réseau et le serveur.':e.message),button('Réessayer',()=>{bubble.remove();a.remove();choose(m);ask(q)}))}
 finally{busy=false;update();window.scrollTo(0,document.body.scrollHeight)}
}
$('#composer').onsubmit=e=>{e.preventDefault();let q=input.value.trim();if(!busy&&q&&ready){if(local||key)input.value='';ask(q)}}
input.oninput=update;input.onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing&&!matchMedia('(pointer:coarse)').matches){e.preventDefault();$('#composer').requestSubmit()}}
fetch('/status').then(r=>r.json()).then(d=>{local=d.local;ready=true;const copyMode=$('[data-mode="pointer"]');copyMode.hidden=!d.pointer;if(d.copy_version)copyMode.textContent='Copie '+d.copy_version;$('#mobile').hidden=!(local&&d.wifi);$('#state').classList.add('ok');$('#state').textContent=local?'PC local':'Wi-Fi local';if(!local&&!key)connect();update()}).catch(()=>{$('#state').textContent='Hors connexion';notice('Relance Axalis sur le PC, puis actualise la page.')})
update()
