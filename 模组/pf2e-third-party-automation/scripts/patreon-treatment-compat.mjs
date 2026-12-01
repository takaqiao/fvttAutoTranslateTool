// Patreon applies these world settings to the real check's domains. A missing
// setting means the owner must confirm the dice audience manually.
export function patreonChangesTreatmentMode({game,user,token,domains,mode}){
 if(!game.modules?.get('patreon-v3')?.active||mode===(user.isGM?'gm':'blind'))return false;
 const get=key=>game.settings.get('patreon-v3',key);
 const skills=value=>value.split(',').map(skill=>skill.trim().toLowerCase()).filter(Boolean);
 try{
  if(token.hidden&&get('hiddenTokenBlindRoll')!==false)return true;
  const blind=get('blindRoll');
  if(blind===false)return false;
  if(blind!==true)return true;
  const only=skills(get('onlySkillBlindRoll'));
  if(only.length)return domains.some(domain=>only.includes(domain));
  const skip=skills(get('skipSkillBlindRoll'));
  return !domains.some(domain=>skip.includes(domain));
 }catch{return true}
}
