import test from 'node:test';
import assert from 'node:assert/strict';
import {installSpeakerBordersPatch} from '../scripts/patches/speaker-borders.mjs';
import {installCollapsedPlaylistsPatch,PLAYLIST_STYLE_ID} from '../scripts/patches/collapsed-playlists.mjs';

function rig({sundry=true,enabled=false,gm=true,asset=true}={}){
  const hooks=new Map(),frames=new Map(),requests=[],observed=[],participants={},users=new Map();
  let counter=0,listener;
  const scene={id:'testScene',tokens:new Map()};
  const canvas={ready:true,scene,level:{id:'ground'},tokens:{controlled:[]}};
  const store={
    get:()=>({participants,service:{id:modules.has('modular-av-livekit')?'livekit':'p2p'}}),
    subscribe(selector,fn){
      assert.equal(selector(this.get()),participants);
      listener=fn;
      return ()=>{listener=null;};
    }
  };
  const modules=new Map([['modular-av',{active:true,api:{state:store}}],['sundry',{active:sundry}]]);
  const game={modules,users,settings:{get:(id,key)=>{
    assert.deepEqual([id,key],['sundry','display.voice-activity.enabled']);
    return enabled;
  }},time:{serverTime:12}};
  const texture={valid:true};
  class Shape{
    anchor={set:n=>{this.anchorValue=n;}};
    position={set:(x,y)=>{this.xy=[x,y];}};
    constructor(t){this.texture=t;}
    lineStyle(){}
    drawCircle(){}
    destroy(){assert(!this.parent);assert(!this.destroyed);this.destroyed=true;}
  }
  const manager={effects:[],endEffects:async q=>requests.push(q)};
  const runtime={game,canvas,performance:{timeOrigin:555},Sequencer:{EffectManager:manager},PIXI:{Sprite:Shape,Graphics:Shape},
    foundry:{canvas:{loadTexture:async src=>{observed.push(src);return asset?texture:null;}}},
    Hooks:{
      on:(k,fn)=>{hooks.set(++counter,{k,fn});return counter;},
      off:(k,id)=>{assert.equal(hooks.get(id).k,k);hooks.delete(id);}
    },
    requestAnimationFrame:fn=>{frames.set(++counter,fn);return counter;},
    cancelAnimationFrame:id=>frames.delete(id)
  };
  function token(id){
    const doc={id,parent:scene,level:'ground',rendered:true,uuid:'Scene.testScene.Token.'+id};
    scene.tokens.set(id,doc);
    return doc.object={w:100,h:80,document:doc,visible:true,isVisible:true,children:[],
      addChild(node){assert(!this.destroyed);this.children.push(node);node.parent=this;},
      removeChild(node){assert.equal(node.parent,this);this.children.splice(this.children.indexOf(node),1);node.parent=null;}
    };
  }
  function user(id,...tokens){
    const u={id,active:true,character:tokens.length?{getActiveTokens:()=>tokens}:null};
    participants[id]={active:true,connected:true,speaking:true,muted:false,blockedAudio:false};
    users.set(id,u);
    return u;
  }
  game.user=user('self');
  game.user.isGM=gm;
  if(gm)users.activeGM=game.user;
  const emit=(k,...args)=>Promise.all([...hooks.values()].filter(h=>h.k===k).map(h=>h.fn(...args)));
  const flush=async()=>{await Promise.resolve();for(const [id,run] of frames){frames.delete(id);run();}};
  const start=()=>installSpeakerBordersPatch({runtime});
  return {game,runtime,users,participants,canvas,scene,texture,token,user,start,emit,flush,observed,requests,manager,hooks,frames,changed:()=>listener?.()};
}

test('renders the installed Sundry texture on the first visible active token for each speaker',async()=>{
  const r=rig(),a=r.token('a'),b=r.token('b'),c=r.token('c');
  a.document.hidden=true;
  r.user('x',a,b);r.user('y',c);r.user('z',b);
  const result=r.start();
  assert.equal(r.start().status,'already-installed');
  await r.flush();
  assert.deepEqual(r.observed,['modules/sundry/assets/border/default.png']);
  assert.equal(result.stats.active,2);
  assert.equal(a.children.length,0);
  const [node]=b.children;
  assert.equal(b.children.length,1);
  assert.equal(node.texture,r.texture);
  assert.equal(node.eventMode,'none');
  assert.equal(node.anchorValue,.5);
  assert.deepEqual(node.xy,[50,40]);
  assert.deepEqual([node.width,node.height],[150,120]);
  for(let i=0;i<60;i++)r.changed();
  assert.equal(r.frames.size,1);
  b.w=200;
  await r.flush();
  assert.equal(b.children[0],node);
  assert.equal(node.width,300);
  assert.equal(result.stats.shown,2);
  result.restore();
  assert.equal(r.hooks.size,0);
  assert.equal(node.destroyed,true);
  assert.equal(r.texture.valid,true);
  assert.equal(result.stats.active,0);
  r.changed();
  assert.equal(r.frames.size,0);
});

test('quiet, blocked, muted, disconnected or unassigned speakers leave no indicator',async()=>{
  const r=rig({asset:false}),t=r.token('x'),u=r.user('p',t);
  const {stats}=r.start();
  await r.flush();
  assert.equal(t.children.length,1);
  for(const [key,value] of Object.entries({active:false,speaking:false,blockedAudio:true,muted:true,connected:false})){
    r.participants.p[key]=value;r.changed();await r.flush();
    assert.equal(t.children.length,0,key);
    r.participants.p[key]=!value;r.changed();await r.flush();
    assert.equal(t.children.length,1);
  }
  u.active=false;await r.emit('userConnected',u,false);await r.flush();
  assert.equal(t.children.length,0);
  u.active=true;u.character=null;
  await r.emit('updateUser',u);await r.flush();
  assert.equal(t.children.length,0);
  delete r.participants.p;
  r.changed();await r.flush();
  assert.equal(stats.errors,0);
});

test('LiveKit rejoin with the same identity uses the new remote instance, and detaches from replaced rooms',async()=>{
  const r=rig(),t=r.token('remote'),self=r.token('local');
  r.user('p',t);
  r.canvas.tokens.controlled=[self];
  r.participants.p.speaking=false;
  let observer;
  function createRoom(){
    const listeners=new Map();
    return {state:'connected',remoteParticipants:new Map(),listeners,
      on(key,fn){listeners.set(key,fn);},off(key,fn){if(listeners.get(key)===fn)listeners.delete(key);},
      emit(key){listeners.get(key)?.();}};
  }
  const room=createRoom(),next=createRoom();
  const old={identity:'p',isSpeaking:true,isMicrophoneEnabled:true};
  room.remoteParticipants.set('p',old);
  r.game.modules.set('modular-av-livekit',{active:true,api:{room:{
    get:()=>room,subscribe:fn=>{observer=fn;return ()=>{observer=null;};}
  }}});
  const {restore}=r.start();
  await r.flush();
  assert.equal(t.children.length,1);
  assert.equal(self.children.length,1);
  room.remoteParticipants.delete('p');
  room.activeSpeakers=[old];
  room.emit('participantDisconnected');
  await r.flush();
  assert.equal(t.children.length,0);
  const rejoined={identity:'p',isSpeaking:false,isMicrophoneEnabled:true};
  room.remoteParticipants.set('p',rejoined);
  r.participants.p.speaking=true;r.changed();await r.flush();
  assert.equal(t.children.length,0);
  r.participants.p.speaking=false;
  rejoined.isSpeaking=true;room.emit('activeSpeakersChanged');await r.flush();
  assert.equal(t.children.length,1);
  r.participants.p.muted=true;r.changed();await r.flush();
  assert.equal(t.children.length,0);
  r.participants.p.muted=false;
  observer(null);r.participants.p.speaking=true;r.changed();await r.flush();
  assert.equal(t.children.length,0);
  room.emit('activeSpeakersChanged');assert.equal(r.frames.size,0);
  observer(next);await r.flush();
  assert.equal(room.listeners.size,0);
  assert.equal(t.children.length,0);
  next.remoteParticipants.set('p',rejoined);next.emit('activeSpeakersChanged');await r.flush();
  assert.equal(t.children.length,1);
  rejoined.isMicrophoneEnabled=false;next.emit('trackMuted');await r.flush();
  assert.equal(t.children.length,0);
  rejoined.isMicrophoneEnabled=true;next.emit('trackUnmuted');await r.flush();
  assert.equal(t.children.length,1);
  next.state='disconnected';next.emit('connectionStateChanged');await r.flush();
  assert.equal(t.children.length,0);
  restore();
  assert.equal(next.listeners.size,0);
  assert.equal(observer,null);
});

test('self selection stays local, never guessed from someone else’s controls',async()=>{
  const r=rig({sundry:false}),t=r.token('x');
  r.user('remote');
  r.canvas.tokens.controlled=[t];
  r.participants.self.speaking=false;
  r.start();await r.flush();
  assert.equal(t.children.length,0);
  r.participants.self.speaking=true;r.changed();await r.flush();
  assert.equal(t.children.length,1);
  r.canvas.tokens.controlled=[];await r.emit('controlToken');await r.flush();
  assert.equal(t.children.length,0);
  assert.deepEqual(r.observed,[]);
});

test('hidden, preview, off-level and stale placeables are excluded even for the GM',async()=>{
  const r=rig(),t=r.token('old'),u=r.user('p',t);
  const {stats}=r.start();
  await r.flush();
  for(const [obj,k,v] of [[t,'isVisible',false],[t,'visible',false],[t,'isPreview',true],
    [t.document,'hidden',true],[t.document,'level','up'],[t.document,'parent',{}],
    [t.document,'rendered',false],[t.document,'object',{}]]){
    const was=obj[k];
    obj[k]=v;await r.emit('sightRefresh');await r.flush();
    assert.equal(t.children.length,0,k);
    obj[k]=was;await r.emit('drawToken',t);await r.flush();
    assert.equal(t.children.length,1,k);
  }
  await r.emit('destroyToken',t);
  assert.equal(t.children.length,0);
  t.destroyed=true;
  Object.defineProperty(t,'w',{get(){throw Error('old token read');}});
  const replacement=r.token('old');
  u.character.getActiveTokens=()=>[t,replacement];
  await r.emit('drawToken',replacement);await r.flush();
  assert.equal(replacement.children.length,1);
  r.changed();await r.emit('canvasTearDown');await r.flush();
  assert.equal(replacement.children.length,0);
  await r.emit('canvasReady');await r.flush();
  assert.equal(replacement.children.length,1);
  assert.equal(stats.errors,0);
});

test('does not start with the old detector on or a missing call API',async()=>{
  const conflict=rig({enabled:true});
  assert.equal(conflict.start().reason,'sundry-voice-enabled');
  await conflict.flush();
  assert.equal(conflict.hooks.size,0);
  const r=rig();
  r.game.modules.get('modular-av').api=null;
  assert.equal(r.start().status,'unsupported-runtime');
  r.game.modules.delete('modular-av');
  assert.equal(r.start().reason,'module-inactive');
});

test('the designated GM retires only pre-existing Sundry token indicators, once by exact scene and id',async()=>{
  for(const gm of [false,true]){
    const r=rig({gm}),t=r.token('a');
    const example={name:'voice-activity-u',creatorUserId:'u',file:'modules/sundry/assets/border/default.png',
      source:t.document.uuid,sceneId:r.scene.id,creationTimestamp:123,attachTo:{active:true},
      persist:true,temporary:false,scaleToObject:{scale:1.5}};
    const add=(id,overrides={},allowed=true)=>r.manager.effects.push({id,userCanDelete:allowed,data:{_id:id,...example,...overrides}});
    add('expected');add('denied',{},false);
    [{_id:'different'},{file:'unrelated'},{name:'other'},{creatorUserId:'other'},{source:'Scene.testScene.Token.x'},
     {source:'Scene.other.Token.a'},{sceneId:'other'},{creationTimestamp:556},{persist:false},{temporary:true},
     {attachTo:{}},{scaleToObject:{scale:2}},{persistOptions:{persistTokenPrototype:true}}]
      .forEach((override,i)=>add('other'+i,override));
    const {stats}=r.start();
    await r.emit('sequencerEffectManagerReady');
    await r.flush();
    assert.deepEqual(r.requests,gm?[{sceneId:'testScene',effects:['expected']}]:[]);
    assert.equal(stats.retired,gm?1:0);
    assert.equal(stats.errors,0);
  }
});

test('playlist CSS has no effect outside the collapsed playlist tracks and installs once',()=>{
  const nodes=new Map();
  const runtime={document:{head:{append:el=>nodes.set(el.id,el)},getElementById:id=>nodes.get(id),createElement:()=>({})}};
  assert.equal(installCollapsedPlaylistsPatch({runtime}).status,'installed');
  assert.equal(installCollapsedPlaylistsPatch({runtime}).status,'already-installed');
  assert.equal(nodes.size,1);
  const css=nodes.get(PLAYLIST_STYLE_ID).textContent;
  assert.match(css,/^#playlists \.directory-list \.playlist:not\(\.expanded\) > \.expandable > \.wrapper > \.playlist-sounds \{/);
  assert.match(css,/content-visibility: hidden/);
  assert.match(css,/250ms allow-discrete/);
  assert.equal(css.split('{').length,2);
});
