import {createHash} from 'node:crypto';
import {NATIVE_DAMAGE_CONTRACT,NATIVE_IWR_BRIDGE_PROTOCOL,isNativeDamageContract} from '../../scripts/native-iwr-profiles.mjs';
import {sourceText,nativeMethod,bridgeStatement,automaticDescriptor,NATIVE_DAMAGE_REFERENCE,bindNativeDamage,nativeDamageLocals,insertDamageCallback} from '../../scripts/native-source-shapes.mjs';

const hash=value=>createHash('sha256').update(value).digest('hex');
const methodAnchor='\tasync applyDamage({';
function bridgeLine(descriptor){return '\tstatic thirdPartyNativeIWRBridge = Object.freeze('+JSON.stringify(descriptor).slice(0,-1)+',"applyDamage":this.prototype.applyDamage});'}
const bridgeDescriptor=(source,version,method)=>({version:String(version??''),sourceSHA256:hash(source),protocol:NATIVE_IWR_BRIDGE_PROTOCOL,sourceContract:NATIVE_DAMAGE_CONTRACT,methodSHA256:hash(method)});
/** Qualify applyDamage by its shape and install the IWR continuation in the
 * method's own names. The version and hashes in the descriptor record the
 * input; they do not select or authorize the patch. */
export function buildNativeBridge({source,version}={}){
 const text=sourceText(source),method=nativeMethod(text);
 const hasBridge=text.includes('thirdPartyNativeIWRBridge'),hasCallback=text.includes('thirdPartyIWR');
 const original=bindNativeDamage(method,'original');
 if(original){
  if(hasBridge||hasCallback)throw Error('native-bridge-seam-partial');
  const patched=insertDamageCallback(method,nativeDamageLocals(original));
  // The patched reference rendered in this build's names is the independent expectation.
  if(patched!==original.render(NATIVE_DAMAGE_REFERENCE.patched,{within:'class'}))throw Error('native-bridge-seam-output');
  const descriptor=bridgeDescriptor(source,version,patched),at=text.indexOf(methodAnchor);
  const output=text.slice(0,at)+bridgeLine(descriptor)+'\n\t'+patched+text.slice(at+1+method.length);
  if(nativeMethod(output)!==patched)throw Error('native-bridge-seam-output');
  return {status:'patch',buffer:Buffer.from(output),descriptor};
 }
 if(!bindNativeDamage(method,'patched'))throw Error('native-bridge-seam-method');
 if(!hasBridge||(text.match(/const thirdPartyIWR/g)??[]).length!==1)throw Error('native-bridge-seam-partial');
 const statement=bridgeStatement(text);
 if(!statement.includes('"sourceContract"'))throw Error('native-bridge-seam-descriptor');
 const descriptor=automaticDescriptor(statement);
 if(!isNativeDamageContract(descriptor.sourceContract)||descriptor.methodSHA256!==hash(method)||descriptor.protocol!==NATIVE_IWR_BRIDGE_PROTOCOL||!/^[a-f0-9]{64}$/.test(descriptor.sourceSHA256))throw Error('native-bridge-seam-descriptor');
 return {status:'unchanged',buffer:Buffer.from(source),descriptor};
}
