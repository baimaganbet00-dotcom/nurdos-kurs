// node render.js stills t1 t2 ... | node render.js full     (OUT=folder SCENE=scene.html)
const {chromium}=require('playwright'),fs=require('fs'),{execFileSync}=require('child_process');
const O=process.env.OUT||'/tmp/idea',FPS=60,N=300,W=4;fs.mkdirSync(O,{recursive:true});
async function work(k,F){const b=await chromium.launch(),g=await b.newPage({viewport:{width:1080,height:1920}});
 g.on('pageerror',e=>console.log('ERR',e));await g.goto('file://'+require('path').resolve(process.env.SCENE||__dirname+'/scene.html'));await g.evaluate(()=>document.fonts.ready.then(()=>0));
 if(!k)fs.writeFileSync(O+'/ev.json',JSON.stringify(await g.evaluate(()=>EV)));
 for(const[i,t]of F){await g.evaluate(t=>renderFrame(t),t);await g.screenshot({path:`${O}/${String(i).padStart(4,'0')}.jpg`,type:'jpeg',quality:97})}
 await b.close()}
(async()=>{const[m,...T]=process.argv.slice(2);
 if(m=='stills'){await work(0,T.map((t,i)=>[9000+i,+t]));
  execFileSync('ffmpeg',['-v','error','-y','-start_number','9000','-i',O+'/%04d.jpg','-vf',`scale=480:-1,tile=${Math.min(4,T.length)}x${Math.ceil(T.length/4)}`,'-frames:v','1',O+'/sheet.png'])}
 else{const F=[...Array(N).keys()].map(i=>[i,i/FPS]);await Promise.all([...Array(W).keys()].map(k=>work(k,F.filter((_,i)=>i%W==k))))}})();
