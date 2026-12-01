import {values} from '../salubrious-kiss-rules.mjs';
export const improvedRefocusSlugs=new Set(['bloodline','bonded','conflux','devoted','domain','hex','inspirational','link','meditative','primal','wardens'].flatMap(name=>[`${name}-focus`,`${name}-wellspring`]));
export const isSuppressedItem=item=>!!(item?.suppressed||item?.isSuppressed||item?.system?.suppressed);
export function refocusUnsupported(items){return values(items).filter(i=>!isSuppressedItem(i)&&i.type==='feat'&&improvedRefocusSlugs.has(i.slug??i.system?.slug)).map(i=>i.slug??i.system?.slug)}
// Numeric native healing bypasses vitality/IWR qualification. Match the
// existing Salubrious Kiss gate, using this patient's prepared data, not its
// shared HP master's physiology. Mundane Treat Wounds does not use this gate.
export function canReceiveVitalityHealing(actor){
  const hp=actor?.hitPoints??actor?.system?.attributes?.hp;
  return actor?.modeOfBeing==='living'&&!actor.isDead&&hp?.negativeHealing===false&&Number.isFinite(hp.value)&&Number.isFinite(hp.max)&&hp.max>0&&
    !values(actor.attributes?.immunities).some(i=>['healing','vitality','object-immunities','custom'].includes(i.type)||i.definition||i.exceptions?.length);
}
export function wardCapacity({wardMedic,medicineRank}) {return wardMedic&&medicineRank>=2?2**(Math.min(4,medicineRank)-1):1}
export function immunityExpiry(item,now) {
  if(item.isExpired===true||item.remainingDuration?.expired===true)return null;
  const explicit=item.flags?.['pf2e-third-party-automation']?.salubriousKiss?.expiresAt;
  if(Number.isFinite(explicit))return explicit;
  const start=item.system?.start?.value,duration=item.system?.duration;
  const multiplier={rounds:6,minutes:60,hours:3600,days:86400}[duration?.unit];
  if(Number.isFinite(start)&&Number.isFinite(duration?.value)&&multiplier)return start+duration.value*multiplier;
  if(Number.isFinite(item.remainingDuration?.remaining))return now+item.remainingDuration.remaining;
  return Infinity;
}
