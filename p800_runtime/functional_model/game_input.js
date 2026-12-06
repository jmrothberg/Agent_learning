// Per-game listeners sit behind the session's menu handling and viewport mapping.
var _ku_handlers=[[],[],[],[],[],[]];
// @keys
var _ku_keysInstalled=false;
// @repeat
var _ku_held=null,_ku_repeatPending=false;
// @end-repeat
// @end-keys
// @pointer
var _ku_mouseInstalled=false,_ku_captured=false,_ku_pressed=false;
var _ku_clickTime=-1000,_ku_clickX=0,_ku_clickY=0,_ku_dragX=0,_ku_dragY=0;

// @end-pointer
function _ku_dispatch(slot,event){
    var list=_ku_handlers[slot],fn;
    for(var i=0;i<list.length;i++){fn=list[i];fn(event);}
}
function _ku_listen(slot,add,fn){
    var list=_ku_handlers[slot],next=[];
    for(var i=0;i<list.length;i++){
        if(list[i]===fn){if(add)return;}
        else next.push(list[i]);
    }
    if(add)next.push(fn);
    _ku_handlers[slot]=next;
    // @keys
    if(slot<2 && !_ku_keysInstalled){
        _ku_keysInstalled=true;
        tbSessionListen("keydown",_ku_down);
        tbSessionListen("keyup",_ku_up);
    }
    // @end-keys
    // @pointer
    if(slot>=2 && !_ku_mouseInstalled){
        _ku_mouseInstalled=true;
        tbSessionListen("mousedown",_ku_press);
        tbSessionListen("mousemove",_ku_drag);
        tbSessionListen("mouseup",_ku_release);
    }
    // @end-pointer
}
// @keys
function _ku_keyName(k,right){
    if(k===16)return right?"ShiftRight":"ShiftLeft";
    if(k===17)return right?"ControlRight":"ControlLeft";
    if(k===18)return right?"AltRight":"AltLeft";
    if(k===91)return right?"MetaRight":"MetaLeft";
    return _ku_keyTable(k);
}
function _ku_key(e,down){
    var k=e.keyCode,mod=k===16 || k===17 || k===18 || k===91;
    var side=mod?(e.charCode===1 || e.location===2?2:1):0;
    e.code=_ku_keyName(k,side===2);e.location=side;e.timeStamp=Date.now();
    if(mod)e.charCode=0;
    // @repeat
    var node=_ku_held,prev=null;
    while(node && (node.k!==k || node.side!==side)){prev=node;node=node.next;}
    e.repeat=down && !!node;
    if(down && !node){
        _ku_held={k:k,side:side,event:e,wait:24,next:_ku_held};
        if(!_ku_repeatPending){_ku_repeatPending=true;tbSessionFrame(_ku_repeatKeys);}
    }
    if(!down && node){
        if(prev)prev.next=node.next;
        else _ku_held=node.next;
    }
    // @end-repeat
    _ku_dispatch(down?0:1,e);
}
function _ku_down(e){_ku_key(e,true);}
function _ku_up(e){_ku_key(e,false);}
// @repeat
function _ku_repeatKeys(){
    var node=_ku_held;
    while(node){
        node.wait--;
        if(node.wait===0){
            var e=node.event;
            node.wait=3;
            if(!node.side)_ku_dispatch(0,{type:"keydown",key:e.key,keyCode:node.k,code:e.code,
                location:0,charCode:e.charCode,timeStamp:Date.now(),repeat:true});
        }
        node=node.next;
    }
    _ku_repeatPending=!!_ku_held;
    if(_ku_repeatPending)tbSessionFrame(_ku_repeatKeys);
}
// @end-repeat
// @end-keys
// @pointer
function _ku_capture(id){if(id===1 && _ku_pressed)_ku_captured=true;}
function _ku_uncapture(id){if(id===1)_ku_captured=false;}
function _ku_hasCapture(id){return id===1 && _ku_captured;}
function _ku_pointer(slot,name,e){
    _ku_dispatch(slot,{type:name,pointerId:1,pointerType:"mouse",isPrimary:true,
        clientX:e.clientX,clientY:e.clientY,offsetX:e.offsetX,offsetY:e.offsetY,
        x:e.clientX,y:e.clientY,movementX:e.movementX,movementY:e.movementY,
        button:e.button,buttons:e.buttons,timeStamp:Date.now()});
}
function _ku_press(e){
    _ku_pressed=true;_ku_dragX=e.clientX;_ku_dragY=e.clientY;
    _ku_pointer(2,"pointerdown",e);
}
function _ku_drag(e){_ku_pointer(3,"pointermove",e);}
function _ku_release(e){
    if(!_ku_pressed)return;
    _ku_pointer(4,"pointerup",e);
    _ku_pressed=false;_ku_captured=false;
    var x=e.clientX,y=e.clientY,now=Date.now();
    if(e.button!==0 || Math.abs(x-_ku_dragX)>4 || Math.abs(y-_ku_dragY)>4){_ku_clickTime=-1000;return;}
    if(now-_ku_clickTime<=500 && Math.abs(x-_ku_clickX)<=4 && Math.abs(y-_ku_clickY)<=4){
        _ku_pointer(5,"dblclick",e);_ku_clickTime=-1000;
    } else {_ku_clickTime=now;_ku_clickX=x;_ku_clickY=y;}
}
// @end-pointer
