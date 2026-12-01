/** A failure the player can fix themselves; its message is shown as written. */
export class UserFacingError extends Error{
 constructor(message,options){super(message,options);this.name='UserFacingError';}
}
/** A repeated event that another run already handles; nobody is notified. */
export class AlreadyHandledError extends Error{
 constructor(message,options){super(message,options);this.name='AlreadyHandledError';}
}
/** The player closed or declined a choice; the usage ends as cancelled, not as an error. */
export class ChoiceCancelled extends Error{
 constructor(message='已取消。'){super(message);this.name='ChoiceCancelled';}
}
// Compare by name as well: a second copy of this module defines its own classes.
export const isUserFacing=error=>error instanceof UserFacingError||error?.name==='UserFacingError';
export const isAlreadyHandled=error=>error instanceof AlreadyHandledError||error?.name==='AlreadyHandledError';
export const isChoiceCancelled=error=>error instanceof ChoiceCancelled||error?.name==='ChoiceCancelled';

// A socket reply carries only text; these keep the kind of failure across it.
export const failedReply=error=>({ok:false,error:String(error?.message??error),...isUserFacing(error)?{userFacing:true}:isAlreadyHandled(error)?{alreadyHandled:true}:isChoiceCancelled(error)?{cancelled:true}:{}});
/** Rebuild the error behind a failed reply; `internal` builds any other failure. */
export const replyError=(reply,fallback,internal=Error)=>reply?.userFacing?new UserFacingError(reply.error):reply?.alreadyHandled?new AlreadyHandledError(reply.error):reply?.cancelled?new ChoiceCancelled(reply.error):internal(reply?.error??fallback);
