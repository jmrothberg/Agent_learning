// FAT root filenames are shared with fsRead. The small I/O window is used
// only during synchronous clip loading. Loaded samples live in dedicated RAM.
var _ku_pcmUsed=0,_ku_pcmCache,_ku_pcmOwners=[],_ku_pcmNext=0;
function _ku_audio(name) {
    var sound={src:name || "",currentTime:0,channel:-1,error:0,loop:false,_clip:null};
    sound.play=function(){return _ku_playClip(sound);};
    sound.pause=function(){return _ku_stopClip(sound);};
    return sound;
}
function _ku_pcmU16(i) {return stgRead(378000+i)+256*stgRead(378001+i);}
function _ku_pcmU32(i) {return _ku_pcmU16(i)+65536*_ku_pcmU16(i+2);}
function _ku_pcmRead(off,n) {return fsRead(377984,off,378000,n)===n;}
function _ku_loadClip(name) {
    if(typeof name!=="string" || !name.length || name.length>12)return 0;
    name=name.toUpperCase();
    var clip=_ku_pcmCache,i,off=12,fmt=0,rate=0,channels=0,bits=0,align=0;
    while(clip){if(clip.name===name)return clip;clip=clip.next;}
    for(i=0;i<name.length;i++)stgWrite(377984+i,strByte(name,i));
    stgWrite(377984+i,0);
    if(!_ku_pcmRead(0,12) || _ku_pcmU32(0)!==1179011410 || _ku_pcmU32(8)!==1163280727)return 0;
    var end=_ku_pcmU32(4)+8,tag,n;
    while(off+8<=end) {
        if(!_ku_pcmRead(off,8))return 0;
        tag=_ku_pcmU32(0);n=_ku_pcmU32(4);off+=8;
        if(n>end-off)return 0;
        if(tag===544501094) {
            if(n<16 || !_ku_pcmRead(off,16))return 0;
            fmt=_ku_pcmU16(0);channels=_ku_pcmU16(2);rate=_ku_pcmU32(4);
            align=_ku_pcmU16(12);bits=_ku_pcmU16(14);
        }
        if(tag===1635017060) {
            if(fmt!==1 || (channels!==1 && channels!==2) || (bits!==8 && bits!==16) ||
               rate<1000 || rate>96000 || align!==channels*bits/8 || n%align!==0)return 0;
            var samples=n/align,start=_ku_pcmUsed,done=0,j,v;
            if(!samples || samples>65536-start)return 0;
            while(done<n) {
                var chunk=Math.min(512,n-done);
                if(!_ku_pcmRead(off+done,chunk))return 0;
                for(i=0;i<chunk;i+=align) {
                    v=0;
                    for(j=0;j<channels;j++) {
                        var at=i+j*(bits/8),byte;
                        if(bits===8)byte=stgRead(378000+at)-128;
                        else {byte=stgRead(378001+at);if(byte>=128)byte-=256;}
                        v+=byte;
                    }
                    if(toolbox(17,start+(done+i)/align,Math.floor(v/channels)&255,0)!==1)return 0;
                }
                done+=chunk;
            }
            clip={name:name,start:start,length:samples,rate:rate,next:_ku_pcmCache};
            _ku_pcmUsed+=samples;_ku_pcmCache=clip;return clip;
        }
        off+=n+(n%2);
    }
    return 0;
}
function _ku_playClip(sound) {
    if(sound.loop && toolbox(25,0,2,0)!==1296385074){sound.error=2;return false;}
    var clip=_ku_loadClip(sound.src);
    if(!clip){sound.error=1;return false;}
    var mask=toolbox(25,0,0,0),lane=sound.channel,i;
    if(lane<0 || _ku_pcmOwners[lane]!==sound){
        lane=_ku_pcmNext;
        for(i=0;i<4;i++){if(!(mask&(1<<lane)))break;lane=(lane+1)&3;}
    }
    var skip=Math.min(clip.length,Math.max(0,Math.floor((sound.currentTime || 0)*clip.rate)));
    if(skip===clip.length){_ku_stopClip(sound);return false;}
    if(toolbox(18,lane,Math.round(clip.rate*1.375731712),sound.loop?clip.length:0)!==1 ||
       toolbox(19,lane,clip.start+skip,clip.length-skip)!==1){sound.error=1;return false;}
    var old=_ku_pcmOwners[lane];
    if(old && old!==sound)old.channel=-1;
    sound._clip=clip;
    _ku_pcmOwners[lane]=sound;_ku_pcmNext=(lane+1)&3;sound.channel=lane;sound.error=0;return true;
}
function _ku_stopClip(sound) {
    var lane=sound.channel;
    if(lane>=0 && _ku_pcmOwners[lane]===sound){sound.currentTime=_ku_position(sound);toolbox(19,lane,0,0);_ku_pcmOwners[lane]=undefined;}
    sound.channel=-1;
}

function _ku_position(sound) {
    var lane=sound.channel, clip=sound._clip;
    if(!clip || lane<0 || _ku_pcmOwners[lane]!==sound)return sound.currentTime;
    return (clip.length-toolbox(25,lane,1,0))/clip.rate;
}
function _ku_audioSet(sound,key,value) {
    var lane=sound.channel;
    var running=lane>=0 && _ku_pcmOwners[lane]===sound && (toolbox(25,0,0,0)&(1<<lane));
    if(key==="loop"){
        if(running)sound.currentTime=_ku_position(sound);
        sound.loop=value;
    } else sound.currentTime=value;
    if(running)_ku_playClip(sound);
    return value;
}
