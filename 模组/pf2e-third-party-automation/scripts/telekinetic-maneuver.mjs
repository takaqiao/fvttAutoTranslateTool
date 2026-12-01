export const telekineticManeuvers=[{value:'disarm',label:'卸武'},{value:'shove',label:'推撞'},{value:'reposition',label:'移位'},{value:'trip',label:'摔绊'}];

export function maneuverTarget(game,target){
 const visible=target&&!target.hidden&&(!game.pf2e?.settings?.tokens?.nameVisibility||target.playersCanSeeName===true);
 const name=visible&&(target.name??target.actor?.name);
 return name?`原目标「${name}」`:'原目标';
}

export function restrictedResult(activity,result){
 const recipients=result?.whisper??[];
 return !result||result.blind&&!activity.blind||recipients.length>0&&(!activity.whisper?.length||activity.whisper.some(id=>!recipients.includes(id)));
}

const maneuverEffects={
 disarm:{success:'目标握持变松。对该物品的后续卸武获得 +2 环境加值，目标用它攻击或做需要握紧的检定时承受 −2 环境减值，直到目标松手或交互调整握持。',criticalSuccess:'目标手中的物品掉落在其所在方格。',criticalFailure:'施术者措手不及，持续到自己下回合开始。'},
 shove:{success:'将目标推开 5 尺。施术者可沿同方向行进相同距离。',criticalSuccess:'将目标推开至多 10 尺。施术者可沿同方向行进相同距离。',criticalFailure:'施术者倒地。'},
 reposition:{success:'在触及范围内移动目标至多 5 尺，避开障碍物。',criticalSuccess:'在触及范围内移动目标至多 10 尺，避开障碍物。',criticalFailure:'目标可以移动施术者至多 5 尺，按目标移位成功处理。'},
 trip:{success:'使目标倒地。',criticalSuccess:'使目标倒地，另掷 1d6 钝击伤害。',criticalFailure:'施术者倒地。'},
};

export function maneuverResult({subject,maneuver,outcome,hasWeaponDamage,rerolled=false}){
 const degree={criticalSuccess:'大成功',success:'成功',failure:'失败',criticalFailure:'大失败'}[outcome];
 if(outcome==='flat-check-failed')return `对${subject}的平检未通过，没有进行打击，战技未生效。`;
 if(!degree)return `请 GM 在${rerolled?'保留的':'原'}打击卡核定对${subject}的结果，再处理${maneuver.label}。`;
 const strike=`对${subject}的打击${degree}。`;
 if(outcome==='failure')return strike+`${maneuver.label}没有效果。`;
 const criticalTrip=maneuver.value==='trip'&&outcome==='criticalSuccess';
 const effect=rerolled&&criticalTrip?'使目标倒地。摔绊的 1d6 钝击已掷过就沿用，没掷过就掷一次。':maneuverEffects[maneuver.value][outcome];
 let result=strike+`请按${maneuver.label}的${degree}效果处理，无需再投检定。${effect}`;
 if(!['success','criticalSuccess'].includes(outcome))return result;
 if(rerolled)result+='请从保留的打击卡结算武器伤害。';
 else if(!hasWeaponDamage)return result+'武器伤害还没掷，请先在打击卡上掷伤害，再合算本次伤害。';
 if(criticalTrip)result+='把这 1d6 钝击与本次武器伤害一起核定免疫、弱点和抗力，再应用一次。';
 else if(hasWeaponDamage)result+='请对原目标应用一次武器伤害。';
 return result;
}

export function keptManeuverResult({subject,maneuver,outcome,previousOutcome,privateResult,hasOldDamage}){
 if(privateResult)return '检定已重骰。保留的结果和已经处理的效果请能看到掷骰的人手动调整。';
 const review=previousOutcome===outcome?'战技的结果相同，已经处理过的效果无需再应用。':'如已处理之前的战技结果，请先看目标和施术者的状态、位置及物品，再按保留的结果调整。';
 const undo=hasOldDamage?'旧伤害卡已失效。如已应用，请先在那张伤害卡上撤销。':'';
 const extra=maneuver.value==='trip'&&previousOutcome==='criticalSuccess'&&outcome!=='criticalSuccess'?'若之前已计入摔绊的 1d6 钝击，这部分伤害也要撤销。':'';
 return '检定已重骰。'+review+undo+extra+maneuverResult({subject,maneuver,outcome,rerolled:true});
}
