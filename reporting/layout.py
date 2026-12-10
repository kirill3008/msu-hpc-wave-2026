from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER,TA_RIGHT,TA_JUSTIFY
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image,Flowable
from pygments import lex
from pygments.lexers import CppLexer
from pygments.token import Token
for name,file in [('S','DejaVuSerif.ttf'),('SB','DejaVuSerif-Bold.ttf'),('D','DejaVuSans.ttf'),('Mono','DejaVuSansMono.ttf')]:pdfmetrics.registerFont(TTFont(name,'/usr/share/fonts/truetype/dejavu/'+file))
pdfmetrics.registerFontFamily('S',normal='S',bold='SB',italic='S',boldItalic='SB')
B=ParagraphStyle('B',fontName='S',fontSize=10.5,leading=15,spaceAfter=10,alignment=TA_JUSTIFY)
H=ParagraphStyle('H',parent=B,fontName='SB',fontSize=15,leading=20,spaceAfter=16,alignment=0)
SM=ParagraphStyle('SM',parent=B,fontName='D',fontSize=8,leading=11,alignment=0,spaceAfter=8)
CELL=ParagraphStyle('CELL',parent=SM,fontSize=8,leading=10.5,spaceAfter=0)
C=ParagraphStyle('C',parent=B,alignment=TA_CENTER);F=ParagraphStyle('F',parent=C,fontSize=11,leading=18)
W=A4[0]-104;story=[];sections=[]
def p(t,s=B):story.append(Paragraph(t.replace('—','-').replace('–','-'),s))
def start(t):
 if story:story.append(PageBreak())
 h=Paragraph(t,H);h.anchor='sec'+str(len(sections));sections.append(t);story.append(h)
def table(headers,rows,widths,padding=4):
 t=Table([[Paragraph(escape(str(x)).replace('nan','ожид.'),CELL) for x in row] for row in [headers]+rows],colWidths=[W*x/sum(widths) for x in widths],repeatRows=1)
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e9edf0')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEABOVE',(0,0),(-1,0),.6,colors.black),('LINEBELOW',(0,0),(-1,0),.4,colors.black),('LINEBELOW',(0,-1),(-1,-1),.5,colors.black),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f7f7f7')]),('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),padding),('BOTTOMPADDING',(0,0),(-1,-1),padding)]));story.append(t);story.append(Spacer(1,12))
def fig(file,cap,height):story.append(Image(str(FIG/file),width=W,height=height,kind='proportional'));p(cap,SM)
class Doc(SimpleDocTemplate):
 def afterFlowable(self,f):
  if hasattr(f,'anchor'):self.canv.bookmarkPage(f.anchor);self.canv.addOutlineEntry(f.getPlainText(),f.anchor,0,False)
def code_color(token):
 if token in Token.Comment:return '#537158'
 if token in Token.Keyword:return '#173f9a'
 if token in Token.Literal.String:return '#9c2b34'
 if token in Token.Literal.Number:return '#795017'
 if token in Token.Name.Function:return '#5e2c80'
 if token in Token.Operator:return '#34495e'
 return '#20252b'
class CodeRow(Flowable):
 def __init__(self,runs,number,continuation):
  Flowable.__init__(self);self.runs=runs;self.number=number;self.continuation=continuation;self.width=W;self.height=10.2
 def draw(self):
  c=self.canv;c.setFillColor(colors.HexColor('#f7f8fa'));c.rect(0,0,W,self.height,stroke=0,fill=1)
  c.setFont('Mono',6.6);c.setFillColor(colors.HexColor('#78818b'));c.drawRightString(25,2,'·' if self.continuation else str(self.number))
  x=34;c.setFont('Mono',7.5)
  for color,content in self.runs:
   c.setFillColor(colors.HexColor(color));c.drawString(x,2,content);x+=pdfmetrics.stringWidth(content,'Mono',7.5)
  assert x<=W+0.1,(self.number,x,W)
def highlighted_source(text):
 rows=[];chars=[];number=1
 def emit():
  remaining=list(chars);continuation=False
  while remaining or not continuation:
   count=min(100,len(remaining))
   if len(remaining)>100:
    candidates=[i+1 for i in range(60,100) if remaining[i][1] in ' ,;']
    if candidates:count=candidates[-1]
   part=remaining[:count];remaining=remaining[count:];runs=[]
   for color,char in part:
    if runs and runs[-1][0]==color:runs[-1]=(color,runs[-1][1]+char)
    else:runs.append((color,char))
   rows.append(CodeRow(runs,number,continuation));continuation=True
 for token,value in lex(text.expandtabs(4),CppLexer(stripnl=False,ensurenl=False)):
  for char in value:
   if char=='\n':emit();chars=[];number+=1
   else:chars.append((code_color(token),char))
 if chars:emit()
 return rows
