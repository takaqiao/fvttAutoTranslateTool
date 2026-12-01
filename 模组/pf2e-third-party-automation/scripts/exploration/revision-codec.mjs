const forbiddenKeys=new Set(['__proto__','constructor','prototype']);

function objectKeys(value) {
  if(!value||typeof value!=='object'||![Object.prototype,null].includes(Object.getPrototypeOf(value)))throw Error('invalid-json-record');
  const keys=Reflect.ownKeys(value);
  for(const key of keys){
    if(typeof key!=='string'||forbiddenKeys.has(key))throw Error('invalid-json-key');
    const descriptor=Object.getOwnPropertyDescriptor(value,key);
    if(!descriptor.enumerable||!Object.hasOwn(descriptor,'value'))throw Error('unsupported-json-property');
  }
  return keys;
}

export function canonicalJSON(value) {
  const ancestors=new Set();
  function encode(input){
    if(input===null||typeof input==='string'||typeof input==='boolean')return JSON.stringify(input);
    if(typeof input==='number'){
      if(!Number.isFinite(input))throw Error('invalid-json-number');
      return JSON.stringify(input);
    }
    if(typeof input!=='object')throw Error('unsupported-json-value');
    if(ancestors.has(input))throw Error('cyclic-json-value');
    ancestors.add(input);
    try{
      if(Array.isArray(input)){
        if(Object.getPrototypeOf(input)!==Array.prototype)throw Error('unsupported-json-array');
        const keys=Reflect.ownKeys(input);
        if(keys.length!==input.length+1)throw Error('invalid-dense-json-array');
        const entries=[];
        for(let index=0;index<input.length;index++){
          const descriptor=Object.getOwnPropertyDescriptor(input,String(index));
          if(!descriptor?.enumerable||!Object.hasOwn(descriptor,'value'))throw Error('invalid-dense-json-array');
          entries.push(encode(descriptor.value));
        }
        return '['+entries.join(',')+']';
      }
      const entries=[];
      for(const key of objectKeys(input).sort())if(input[key]!==undefined)entries.push(JSON.stringify(key)+':'+encode(input[key]));
      return '{'+entries.join(',')+'}';
    }finally{ancestors.delete(input)}
  }
  return encode(value);
}
