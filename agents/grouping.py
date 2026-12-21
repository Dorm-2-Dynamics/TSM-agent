"""Isolate tasks after blind classification. No filenames or folder labels reach the model."""
from copy import deepcopy
import re


def rename_text(value, translation, nodes):
    def replace(match):
        key = match[0]
        return translation.get(key,nodes.get(key,key))
    return re.sub(r'(?<![a-zA-Z0-9])(?:V|(?:Sub)?[SM])\d+(?![a-zA-Z0-9])',replace,value)


def rename_records(task, records, number, translation):
    roots = {mode['id'] for s in task['stages'] for mode in s['modes']}
    nodes = {r['mode_id']:f"T{number}"+r['mode_id'] for r in records if r['path'][0] in roots}
    def label(text):
        return rename_text(text,translation,nodes)
    for row in records:
        if row['path'][0] not in roots:
            continue
        path = [f'T{number}'+mid for mid in row['path']]
        yield dict(row, mode_id=path[-1], path=path, reason=label(row['reason']),
                   members=[translation[v] for v in row['members']],
                   retained={translation[v]:label(reason) for v,reason in row['retained'].items()})


def rename_tree(task, number, translation, shallow=False):
    """Reconcile local task IDs for display on the combined timeline."""
    task = deepcopy(task)
    def label(text):
        return re.sub(r'V\d+', lambda m:translation.get(m[0],m[0]),text)
    def rename(node):
        node['id'] = f'T{number}'+node['id']
        for field in ('name','description','goal'):
            if field in node:
                node[field]=label(node[field])
    def visit(stages):
        for stage in stages:
            rename(stage)
            for mode in stage['modes']:
                rename(mode)
                if shallow:
                    mode['stages']=[]
                else:
                    visit(mode['stages'])
    task['id']='T'+str(number)
    task['name']=label(task['name'])
    task['description']=label(task['description'])
    visit(task['stages'])
    return task
