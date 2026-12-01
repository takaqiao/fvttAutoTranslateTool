import {getSourceId} from './native-context.mjs';
import {TRANSCENDENT_DEFLECTION_SOURCE} from './transcendent-deflection-rules.mjs';
import {SPIRITUAL_SCAR_SOURCE} from './spiritual-scar-native.mjs';
import {NATIVE_IWR_STATUS_WORLDS,SPIRITUAL_SCAR_WORLDS,worldFeatureEnabled} from './world-gates.mjs';

export const ELEMENTAL_POWERS_SOURCE='Compendium.battlezoo-eldamon-pf2e.eldamon-features.Item.naawsnBug9EOpzfN';
const values=collection=>Array.from(collection?.values?.()??collection??[]);
const labels={
 'eldamon-electricity':'电击追踪',
 'transcendent-deflection':'靖涛定风剑防伤',
 'spiritual-scar':'精神伤痕',
};
export function nativeIWRFeatures(game,actors=new Set([...values(game.actors),...values(game.scenes?.current?.tokens).map(token=>token.actor)])){
 const found=new Set();
 for(const actor of actors){
  for(const item of values(actor?.items)){
   const source=getSourceId(item);
   if(item.type==='feat'&&source===TRANSCENDENT_DEFLECTION_SOURCE)found.add('transcendent-deflection');
   if(source===ELEMENTAL_POWERS_SOURCE)found.add('eldamon-electricity');
   if(source===SPIRITUAL_SCAR_SOURCE&&worldFeatureEnabled(game,SPIRITUAL_SCAR_WORLDS)&&!game.modules?.get('pf2e-auto-action-tracker')?.active)found.add('spiritual-scar');
  }
 }
 return [...found];
}
export function notifyNativeIWRStatus({game,diagnostic,warn,atUse=false}){
 if(diagnostic.ready||!game.user?.isGM||game.user.id!==game.users?.activeGM?.id)return false;
 if(!atUse&&!worldFeatureEnabled(game,NATIVE_IWR_STATUS_WORLDS))return false;
 const features=diagnostic.unavailableFeatures??nativeIWRFeatures(game);
 if(!features.length)return false;
 warn(`系统更新后 TPA 读不到伤害的抗力和弱点结果：${features.map(key=>labels[key]).join('、')}需 GM 手动结算，普通伤害不受影响。`);
 return true;
}
