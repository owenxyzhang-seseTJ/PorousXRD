from porousxrd.crystal import Cell,Atom,Crystal
from porousxrd.io import write_cif,read_cif
import gemmi


def test_cif_names_with_spaces_unicode_and_quotes(tmp_path):
    c=Crystal(Cell(5,6,7),[Atom('C',[.1,.2,.3])],name='MOF model 示例 "test"')
    p=tmp_path/'structure.cif';write_cif(c,p)
    reopened=read_cif(p)
    assert reopened.cell.a==5 and len(reopened.atoms)==1
    block=gemmi.cif.read(str(p)).sole_block()
    assert gemmi.cif.as_string(block.find_value('_chemical_name_common'))==c.name
