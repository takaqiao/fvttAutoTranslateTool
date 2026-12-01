import {MODULE_ID} from './rules.mjs';

export function renderAvCard({game,message,html,reviewWheel,reviewRestore,onError}){
 const root=html?.[0]??html,flags=message.flags?.[MODULE_ID];
 root?.querySelector?.('.tpa-av-card')?.remove();
 if(!flags||!root?.ownerDocument||message.visible===false||message.isContentVisible===false||message.blind&&!game.user?.isGM)return;
 if(!flags.avCast?.wave&&!flags.avWave&&flags.usage?.action!=='av:wave'&&!flags.avRestore&&!flags.avProcessed?.status?.startsWith('wheel-'))return;
 const doc=root.ownerDocument,section=doc.createElement('section'),activeGM=game.user?.id===game.users.activeGM?.id;
 section.className='tpa-av-card';
 const line=text=>{const p=doc.createElement('p');p.textContent=text;section.append(p);};
 function button(label,run){
  const control=doc.createElement('button');control.type='button';control.textContent=label;
  control.addEventListener('click',async event=>{
   event.preventDefault();event.stopPropagation();control.disabled=true;
   try{await run();}catch(error){onError(error);}finally{control.disabled=false;}
  });section.append(control);
 }
 const cast=flags.avCast,wave=flags.avWave;
 if(wave||cast?.wave||flags.usage?.action==='av:wave'){
  const action=Number(wave?.actions??cast?.actions),rank=message.flags?.pf2e?.origin?.castRank;
  const details=[Number.isInteger(rank)&&rank>0?`${rank}环`:'',[1,2,3].includes(action)?`${action}动作`:''];
  if(cast?.psiCantrip){
   const amp=!cast.amped?'未增幅':cast.alternateAmp==='mental-balm'?'心灵疗愈增幅':cast.alternateAmp==='unknown'?'替代增幅未确定':cast.alternateAmp?`替代增幅（${cast.alternateAmp}）`:'通常增幅';
   details.push(amp);
  }
  const ready=['fire','cold'].includes(wave?.energy)&&cast?.alternateAmp!=='unknown';
  const energy=wave?.energy==='fire'?'火焰':wave?.energy==='cold'?'寒冷':'待定';
  const status=ready?'可掷伤害':flags.usage?.status==='error'||cast?.alternateAmp==='unknown'?'本次施法待 GM 确认':'等待本次施法结算';
  line(`热流谐摆 · ${[energy,...details,status].filter(Boolean).join(' · ')}`);
  if(!ready)for(const damage of root.querySelectorAll?.('[data-action="spell-damage"]')??[])damage.disabled=true;
 }
 const wheel=flags.avProcessed;
 if(game.user?.isGM&&['wheel-uncertain','wheel-reviewed'].includes(wheel?.status)){
  if(wheel.status==='wheel-reviewed')line('熵之轮转 · '+wheel.result);
  else{
   const turn=wheel.turn?.match(/:(\d+):(\d+)$/);
   line('熵之轮转 · '+(turn?`第 ${turn[1]} 轮，第 ${Number(turn[2])+1} 个先攻位。`:'')+(wheel.reason??'本次伤害待 GM 确认。'));
   if(activeGM&&wheel.actorUuid&&!message.flags?.pf2e?.appliedDamage?.isReverted){
    button('冷热伤害已生效，计入原回合',()=>reviewWheel(message,true));
    button('未造成冷热伤害',()=>reviewWheel(message,false));
   }
  }
 }
 const restore=flags.avRestore;
 if(restore){
  const benefit=restore.choice==='healing'?`治疗 ${restore.amount}`:'心灵豁免 +1';
  const status={done:'已结算',expired:'本次心力解放已结束',started:'治疗待 GM 确认',pending:'尚未结算'}[restore.benefit];
  const immunity={done:'已登记',elapsed:'期限已过',pending:'尚未登记'}[restore.immunity];
  line(`心灵再造 · ${benefit}（${status}） · 10分钟免疫${immunity}。`);
  if(activeGM&&['started','pending'].includes(restore.benefit)){
   if(restore.benefit==='started'){
    button('已确认治疗完成，登记结果',()=>reviewRestore(message,'confirm-healing'));
    button('已确认尚未治疗，补发治疗',()=>reviewRestore(message,'apply-healing'));
   }else button('补齐未完成的步骤',()=>reviewRestore(message,'resume'));
  }
 }
 if(section.childElementCount)(root.querySelector('.message-content')??root).append(section);
}
