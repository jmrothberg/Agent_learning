from pathlib import Path
from playwright.sync_api import sync_playwright
import sys
lines=[a.strip().lower() for a in (Path(__file__).resolve().parent/'engine/endgame428.log').read_text().splitlines() if a.strip() and not a.startswith('#')][1:]
with sync_playwright() as pw:
 b=pw.chromium.launch(channel='chromium',headless=True)
 p=b.new_page(viewport={'width':920,'height':560})
 errors=[]
 p.on('pageerror',lambda e:errors.append(str(e)))
 p.on('response',lambda r:errors.append(r.url) if r.status>=400 else None)
 p.set_default_timeout(12000)
 p.goto(sys.argv[1] if len(sys.argv)>1 else 'http://127.0.0.1:18777/index.html')
 p.locator('#start').click()
 p.locator('#place').get_by_text('End of the Road').wait_for()
 seen=set()
 for i,s in enumerate(lines):
  if p.locator('#dialog').is_visible():
   if s in ('yes','no','y','n'):
    p.get_by_role('button',name='Yes' if s[0]=='y' else 'No',exact=True).click()
   else:p.locator('#x').click();p.locator('#line').fill('/'+s);p.locator('#line').press('Enter')
  else:p.locator('#line').fill('/'+s);p.locator('#line').press('Enter')
  p.wait_for_function("n=>document.getElementById('stats').dataset.commands===String(n)",arg=i+1)
  status=p.locator('#stats').evaluate('el=>({...el.dataset})')
  if status['ended']=='true':
   print(p.locator('#panel').inner_text()[-300:])
   break
  seen.add(status['location'])
  if errors:print(i,s,errors);break
  if i%30==0:print(i,s,status['location'],len(seen))
 print('finished',i,'locations',len(seen),errors)
 assert '428 out of a possible 430' in p.locator('#panel').inner_text() and not errors
 b.close()
