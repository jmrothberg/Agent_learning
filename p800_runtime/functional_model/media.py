"""Reference for the KU5P media span and four signed-PCM voices."""
from dataclasses import dataclass, field

@dataclass
class Media:
    registers: list = field(default_factory=lambda: [0]*10)
    ramp: list = field(default_factory=lambda: [0]*256)
    samples: bytearray = field(default_factory=lambda: bytearray(65536))
    voices: list = field(default_factory=lambda: [[0,0,65536,0] for _ in range(4)])

    audio_phase: int = 0
    loops: list = field(default_factory=lambda: [0]*4)

    def advance(self, lane, frames):
        voice = self.voices[lane]
        if not voice[1]:
            return
        count, voice[3] = divmod(voice[3] + frames*voice[2], 65536)
        end = voice[0] + voice[1]
        left = voice[1] - count
        if left <= 0 and self.loops[lane]:
            left = self.loops[lane] - (-left % self.loops[lane])
        voice[1] = max(0, left)
        voice[0] = (end-voice[1]) & 65535

    def video_frame(self):
        # The reference VM advances one sixtieth of a second per frame.
        frames, self.audio_phase = divmod(self.audio_phase + 1_000_000_000, 82*256*60)
        for lane in range(4):
            self.advance(lane, frames)

    def audio_frame(self):
        mixed = 0
        for lane,ch in enumerate(self.voices):
            pos, length, step, fraction = ch
            if length:
                sample = self.samples[pos]
                mixed += sample if sample < 128 else sample-256
                self.advance(lane, 1)
        return mixed

    def execute(self, m, op, a, b, c):
        a,b,c = (x & 0xffffffff for x in (a,b,c))
        if op==16:
            return 0x4d454431
        if op==17 and a<65536:
            self.samples[a]=b&255
            return 1
        if op==18 and a<4 and 0<b<262144 and c<=65536:
            self.loops[a]=c
            self.voices[a][2]=b
            return 1
        if op==19 and a<4 and b<65536 and c<=65536-b:
            self.voices[a]=[b,c,self.voices[a][2],0]
            return 1
        if op==20 and (a<9 or a==9 and b<3):
            self.registers[a]=b
            return 1
        pal=m.canvas.palette
        if op==22 and a<256:
            r,g,blue=pal[a]
            return (r<<16)|(g<<8)|blue
        if op==25:
            if b==1 and a<4:
                return self.voices[a][1]
            if b==2:
                return 0x4d454432
            return sum(1<<i for i,v in enumerate(self.voices) if v[1])
        if op==26 and a<256:
            self.ramp[a]=b
            return 1
        if op not in (21,23,24,27):
            return -1
        x,y=a&65535,a>>16
        if y>=600 or x>=800 or b>800-x:
            return -1
        def signed(v):
            return ((v+0x80000000)&0xffffffff)-0x80000000
        u,v,du,dv,base,stride,height,step,opacity,mode=self.registers
        wrote = False
        clip = m.canvas.scissor
        # Adjacent equal blended colors share a palette index for this span.
        # The next command reads the current palette afresh.
        previous_color = None
        previous_index = 0
        for dx in range(b):
            if clip is not None and not (clip[0] <= x+dx < clip[2] and clip[1] <= y < clip[3]):
                continue
            out=y*800+x+dx
            ink=c
            if op==27:
                ink=self.ramp[max(0,min(255,signed(c+step*dx)>>16))]
            alpha=ink>>24
            if op==27: alpha=(alpha*(opacity&255)+127)//255
            if not alpha: continue
            if op in (24,23):
                index=c&255
                if op==23:
                    sx,sy=signed(u+du*dx)>>16,signed(v+dv*dx)>>16
                    addr=base+sy*stride+sx
                    if not (0<=sx<stride and 0<=sy<height and 768<=addr<16777216):continue
                    index=m.sram.mem[16777216+addr]
                    if not index:continue
                if alpha==255 and not mode:
                    m.canvas.back[out]=index
                    wrote = True
                    continue
                rgb=pal[index]
            else: rgb=((ink>>16)&255,(ink>>8)&255,ink&255)
            dst=pal[m.canvas.back[out]]
            src_weight = 0 if mode==2 else alpha
            dst_weight = 255 if mode==1 else 255-alpha
            target=tuple(min(255,(p*src_weight+q*dst_weight+127)//255) for p,q in zip(rgb,dst))
            if target != previous_color:
                previous_index = min(range(256), key=lambda i: sum(abs(n-v) for n,v in zip(pal[i],target)))
                previous_color = target
            m.canvas.back[out] = previous_index
            wrote = True
        if wrote:
            m.canvas.dirty = True
        return b
