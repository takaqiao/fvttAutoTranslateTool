// The call already decides who is speaking. Keep the indicator on the current
// placeable only. In particular, never keep a ticker reading a previous Token.
const BORDER='modules/sundry/assets/border/default.png';
const NODE='av-v14-hotfix-speaker-border';
const installed=new WeakSet();

function speakers(state,room,self){
  return Object.keys(state.participants??{}).filter(id=>{
    const p=state.participants[id];
    if(!p?.active||!p.connected||p.muted||p.blockedAudio)return false;
    if(id===self||state.service?.id!=='livekit')return p.speaking;
    // A speaker can rejoin with the same identity and a new participant SID.
    // The old identity can remain in activeSpeakers even after disconnection.
    if(room?.state!=='connected')return false;
    const remote=room.remoteParticipants.get(id);
    return remote?.isSpeaking===true&&remote.isMicrophoneEnabled!==false;
  });
}

function visible(t,canvas){
  if(!t||t.destroyed||!t.visible||t.isPreview)return false;
  const doc=t.document;
  return !!doc&&!doc.hidden&&doc.parent===canvas.scene&&doc.level===canvas.level?.id
    &&doc.rendered&&doc.object===t&&t.isVisible;
}

function speakingToken(user,game,canvas){
  if(!user?.active)return;
  const tokens=user.character?.getActiveTokens()??[];
  if(tokens.length)return tokens.find(t=>visible(t,canvas));
  // A remote user's controlled token is private and cannot be inferred from ours.
  if(user===game.user)return canvas.tokens.controlled?.find(t=>visible(t,canvas));
}

function borderNode(PIXI,texture){
  let node;
  if(texture?.valid){
    node=new PIXI.Sprite(texture);
    node.anchor.set(0.5);
  }else{
    node=new PIXI.Graphics();
    node.lineStyle(4,0x91eff6,1);
    node.drawCircle(0,0,60);
  }
  node.name=NODE;
  node.eventMode='none';
  return node;
}

// Sundry 1.13.2 may have left persistent indicators in the current scene when a
// participant disconnected. Never clear by name or change Sequencer's database
// directly. Only the designated GM ends the matching pre-existing token effects.
function oldIndicator(effect,scene,before){
  const d=effect?.data;
  if(!d?.creatorUserId||!d._id||effect.id!==d._id||d.sceneId!==scene.id||
     d.name!=='voice-activity-'+d.creatorUserId||d.file!==BORDER||
     d.persist!==true||d.temporary!==false||d.persistOptions?.persistTokenPrototype||
     d.attachTo?.active!==true||d.scaleToObject?.scale!==1.5||
     !Number.isFinite(d.creationTimestamp)||d.creationTimestamp>=before)return false;
  const token=typeof d.source==='string'&&scene.tokens?.get(d.source.split('.').at(-1));
  return !!token&&token.uuid===d.source&&effect.userCanDelete===true;
}

export function installSpeakerBordersPatch({runtime=globalThis,report=()=>{}}={}){
  const {game,Hooks,PIXI}=runtime;
  const feature='speakerBorders';
  const finish=(status,reason)=>{
    const result={feature,status,reason};
    report(result);
    return result;
  };
  if(installed.has(game))return finish('already-installed');
  const mav=game.modules.get('modular-av');
  const state=mav?.api?.state;
  if(!mav?.active)return finish('skipped','module-inactive');
  if(!state?.subscribe||!state.get||!PIXI?.Sprite||!PIXI.Graphics||!Hooks?.on||
     !runtime.requestAnimationFrame)return finish('unsupported-runtime');
  const sundry=game.modules.get('sundry');
  const originalOn=()=>sundry?.active&&game.settings.get('sundry','display.voice-activity.enabled')!==false;
  if(originalOn())return finish('skipped','sundry-voice-enabled');

  const stats={shown:0,hidden:0,active:0,errors:0,retired:0};
  const rings=new Map(),hooks=[],ending=new Set();
  // Sequencer stores Unix milliseconds. Foundry's serverTime is world uptime.
  const before=runtime.performance?.timeOrigin??Date.now();
  let frame=null,disposed=false,texture,unsubscribe,unwatchRoom,room;
  const on=(key,fn)=>hooks.push([key,Hooks.on(key,fn)]);
  const error=()=>{
    if(++stats.errors===1)runtime.console?.warn('av-v14-hotfix | speakerBorders: failed to update a voice indicator');
  };
  function hide(t){
    const node=rings.get(t);
    if(!node)return;
    rings.delete(t);
    stats.hidden++;
    stats.active=rings.size;
    if(node.destroyed)return;
    node.parent?.removeChild(node);
    node.destroy();
  }
  function clear(){
    if(frame!==null)runtime.cancelAnimationFrame(frame);
    frame=null;
    for(const t of rings.keys())hide(t);
  }
  function update(){
    frame=null;
    const {canvas}=runtime;
    if(disposed||!canvas?.ready||!canvas.tokens)return clear();
    const wanted=new Set();
    for(const id of speakers(state.get(),room,game.user.id)){
      const t=speakingToken(game.users.get(id),game,canvas);
      if(t)wanted.add(t);
    }
    for(const [t,node] of rings){
      if(!wanted.has(t)||node.destroyed||node.parent!==t)hide(t);
    }
    for(const t of wanted){
      if(!rings.has(t)){
        const node=borderNode(PIXI,texture);
        t.addChild(node);
        rings.set(t,node);
        stats.shown++;
        stats.active=rings.size;
      }
      const node=rings.get(t);
      node.position.set(t.w/2,t.h/2);
      node.width=t.w*(texture?.valid?1.5:1.2);
      node.height=t.h*(texture?.valid?1.5:1.2);
    }
  }
  function schedule(){
    if(disposed||frame!==null)return;
    frame=runtime.requestAnimationFrame(()=>{
      try{update();}catch{clear();error();}
    });
  }
  const roomEvents=['activeSpeakersChanged','participantConnected','participantDisconnected',
    'connectionStateChanged','trackMuted','trackUnmuted'];
  function bindRoom(next){
    if(next===room)return;
    if(room)for(const name of roomEvents)room.off(name,schedule);
    room=next;
    if(room)for(const name of roomEvents)room.on(name,schedule);
    schedule();
  }
  async function retire(){
    const manager=runtime.Sequencer?.EffectManager,scene=runtime.canvas?.scene;
    if(disposed||!sundry?.active||!game.user.isGM||game.users.activeGM!==game.user||
       !scene||!manager?.endEffects)return;
    const ids=[];
    try{
      if(originalOn())return;
      for(const effect of manager.effects??[]){
        if(!ending.has(effect.id)&&oldIndicator(effect,scene,before)){
          ids.push(effect.id);
          ending.add(effect.id);
        }
      }
      if(!ids.length)return;
      await manager.endEffects({sceneId:scene.id,effects:ids});
      stats.retired+=ids.length;
    }catch{error();}
    finally{for(const id of ids)ending.delete(id);}
  }
  function restore(){
    disposed=true;
    unsubscribe?.();
    unwatchRoom?.();
    bindRoom(null);
    for(const [name,id] of hooks)Hooks.off(name,id);
    clear();
    installed.delete(game);
  }
  try{
    installed.add(game);
    unsubscribe=state.subscribe(s=>s.participants,schedule);
    const rooms=game.modules.get('modular-av-livekit')?.api?.room;
    if(rooms?.get&&rooms.subscribe){
      unwatchRoom=rooms.subscribe(bindRoom);
      bindRoom(rooms.get());
    }
    for(const name of ['canvasReady','drawToken','updateToken','controlToken','sightRefresh','updateUser','userConnected']){
      on(name,schedule);
    }
    on('destroyToken',t=>{hide(t);schedule();});
    on('canvasTearDown',clear);
    on('sequencerEffectManagerReady',retire);
    // GM handover after a disconnection can happen without a new canvas draw.
    on('userConnected',retire);
    void retire();
    if(sundry?.active&&runtime.foundry?.canvas?.loadTexture){
      Promise.resolve(runtime.foundry.canvas.loadTexture(BORDER)).then(loaded=>{
        if(disposed||!loaded?.valid)return;
        texture=loaded;
        clear();
        schedule();
      }).catch(()=>{/* The vector ring still works without the asset. */});
    }
    schedule();
  }catch(e){restore();throw e;}
  const result={feature,status:'installed',stats,restore};
  report(result);
  return result;
}
