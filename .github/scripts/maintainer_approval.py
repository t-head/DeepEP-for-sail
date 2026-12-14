import base64
import json
import os
from pathlib import Path
import re
import sys

import review_automation as routing
from reviewer_api import GitHub, GitHubError
import reviewer_state

CHECK = 'DeepEP Review Gate'
REVIEW_TRIGGER = '.github/workflows/review-event.yml'
SOURCES = {
    '.github/workflows/review-routing.yml': {'pull_request_target', 'workflow_dispatch'},
    '.github/workflows/review-command.yml': {'pull_request_target'},
    REVIEW_TRIGGER: {'pull_request_review'},
}


def event_pr_number(run, repository, sources=SOURCES):
    if (run['repository']['full_name'] != repository
            or run['event'] not in sources.get(run['path'].split('@', 1)[0], set())):
        raise ValueError('Unexpected review workflow')
    match = re.fullmatch(r'DeepEP review for PR #([1-9][0-9]*)', run['display_title'])
    if not match:
        raise ValueError('Review workflow did not identify a PR')
    number = int(match[1])
    if run['pull_requests'] and not any(item['number'] == number for item in run['pull_requests']):
        raise ValueError('Review workflow title conflicts with its PR association')
    return number


def publish_status(api, sha, state, description):
    api.request('POST', f'/statuses/{sha}', {
        'context': CHECK, 'state': state, 'description': description,
        'target_url': f"https://github.com/{api.repository}/actions/runs/{os.environ['GITHUB_RUN_ID']}"})


def current_approvals(pr, reviews):
    decisions = {}
    for review in sorted(reviews, key=lambda item: (item.get('submitted_at') or '', item['id'])):
        if (review['user']['type'] == 'User'
                and review['state'] in {'APPROVED', 'CHANGES_REQUESTED', 'DISMISSED'}):
            decisions[review['user']['id']] = review
    return {user_id for user_id, review in decisions.items()
            if user_id != pr['user']['id'] and review['state'] == 'APPROVED'
            and review['commit_id'] == pr['head']['sha']}


def module_approval(api, pr, modules, members, record, approvals):
    classification = record['classification']
    if classification is None:
        # Routing is advisory: without a saved classification any listed
        # non-author approval keeps review and merge independent of it.
        required = members - {pr['user']['id']}
        if not required:
            return False, 'No listed module member other than the author remains', set()
        if required & approvals:
            return True, 'Routing unavailable: a listed reviewer approved the current commit', set()
        return False, 'Routing unavailable; awaiting any of ' + ', '.join('@' + api.login(user_id) for user_id in sorted(required)), required
    proposal = routing.validate_classification(classification, pr, modules)
    defaults = routing.default_invitees(proposal['modules'], modules, record['reviewers'], pr['user']['id'])
    history = api.pages(f"/issues/{pr['number']}/timeline")
    required = routing.required_reviewers(pr, modules, history, defaults) & members
    if not required:
        return False, 'At least one invited module member other than the author must remain', set()
    primary_maintainers = {modules[module]['maintainer'] for module in proposal['modules']}
    eligible_maintainers = primary_maintainers | routing.lead_maintainers()
    author_is_maintainer = pr['user']['id'] in primary_maintainers
    if not author_is_maintainer and not (required & eligible_maintainers):
        return False, 'Invite an affected module Maintainer or Lead Maintainer; only primary/secondary Maintainer authors are exempt', set()
    if len(required) < 2 and not author_is_maintainer:
        return False, 'Invite another listed module member; Reviewer authors are not exempt', set()
    if author_is_maintainer:
        if required & approvals:
            return True, 'Maintainer author: a required reviewer approved the current commit', set()
        return False, 'Awaiting approval: any of ' + ', '.join('@' + api.login(user_id) for user_id in sorted(required)), required
    missing = required - approvals
    if missing:
        return False, 'Awaiting approval: ' + ', '.join('@' + api.login(user_id) for user_id in sorted(missing)), missing
    return True, 'All required reviewers approved the current commit', set()


def _read_repo_file(api, path, ref):
    file = api.request('GET', f'/contents/{path}?ref={ref}')
    if file.get('type') != 'file':
        raise ValueError(f'Unexpected repository entry for {path}')
    if file.get('encoding') == 'none':
        file = api.request('GET', f"/git/blobs/{file['sha']}")
    if file.get('encoding') != 'base64':
        raise ValueError(f'Could not read {path}')
    return base64.b64decode(''.join(file['content'].split()), validate=True).decode('utf-8')


def _validate_review_trigger_workflow(content):
    if not re.search(r'(?m)^name:[ \t]*["\']?DeepEP review trigger["\']?[ \t]*$', content):
        raise ValueError('PR review notification workflow must keep name "DeepEP review trigger"')
    if not re.search(
            r'(?m)^run-name:[ \t]*["\']?DeepEP review for PR #\$\{\{[ \t]*github\.event\.pull_request\.number[ \t]*\}\}["\']?[ \t]*$',
            content):
        raise ValueError('PR review notification workflow must keep the expected PR run-name')
    section = re.search(r'(?ms)^on:[ \t]*\n(.*?)(?=^\S|\Z)', content)
    if not section:
        raise ValueError('PR review notification workflow must define pull_request_review triggers')
    trigger = re.search(r'(?ms)^([ \t]+)pull_request_review:[ \t]*\n(.*?)(?=^\1\S|\Z)', section[1])
    if not trigger:
        raise ValueError('PR review notification workflow must trigger on pull_request_review')
    types_match = re.search(r'(?m)^[ \t]+types:[ \t]*\[([^\]]+)\]', trigger[2])
    if types_match:
        types = {item.strip().strip('"\'') for item in types_match[1].split(',')}
    else:
        types = set(re.findall(r'(?m)^[ \t]+-[ \t]*["\']?([a-z_]+)["\']?[ \t]*$', trigger[2]))
    if not {'submitted', 'edited', 'dismissed'} <= types:
        raise ValueError('PR review notification workflow must listen to submitted, edited and dismissed reviews')


def verify_review_trigger(api, pr):
    try:
        api.request('GET', f"/contents/{REVIEW_TRIGGER}?ref={pr['base']['sha']}")
    except GitHubError as error:
        if error.status == 404:
            return 'Base branch does not deploy review-event.yml; refresh the Gate manually after review changes.'
        raise
    files = api.pages(f"/pulls/{pr['number']}/files")
    if len(files) != pr['changed_files']:
        raise ValueError('Incomplete PR file list while verifying review notification workflow')
    touched = [file for file in files
               if file['filename'] == REVIEW_TRIGGER or file.get('previous_filename') == REVIEW_TRIGGER]
    if not touched:
        return None
    if any((file.get('previous_filename') == REVIEW_TRIGGER and file['filename'] != REVIEW_TRIGGER)
           or file['status'] == 'removed' for file in touched):
        raise ValueError('PR must retain the trusted review notification workflow to refresh later verdicts')
    _validate_review_trigger_workflow(_read_repo_file(api, REVIEW_TRIGGER, pr['head']['sha']))
    return None


def refresh(api, number):
    pr = api.request('GET', f'/pulls/{number}')
    if not routing.eligible_pr(api, pr):
        return
    sha = pr['head']['sha']
    publish_status(api, sha, 'pending', 'Checking required reviewers approvals')
    try:
        modules, _ = routing.load_config()
        record = reviewer_state.read_pr_assignment(api, number)
        approvals = current_approvals(pr, api.pages(f'/pulls/{number}/reviews'))
        ready, reason, missing = module_approval(api, pr, modules, routing.listed_members(modules), record, approvals)
        trigger_note = None
        if ready:
            trigger_note = verify_review_trigger(api, pr)
        if routing.snapshot(api.request('GET', f'/pulls/{number}')) != routing.snapshot(pr):
            raise ValueError('PR changed while checking approvals; rerun the Gate')
        description = reason if len(reason) <= 140 else f'Awaiting {len(missing)} reviewers; see Details'
        publish_status(api, sha, 'success' if ready else 'pending', description)
        classification = record['classification']
        summary = f"### Review Gate · PR #{number}\n\n- Current HEAD: `{sha}`\n\n{reason}\n"
        if trigger_note:
            summary += f"\nNote: {trigger_note}\n"
        if classification:
            summary += f"\n- Classified commit: `{classification['head_sha']}`\n"
            summary += '\nClassification reason: ' + routing.safe_text(classification['proposal']['reason']) + '\n'
        if record.get('pending_run_id'):
            summary += f"\n[Retry routing run](https://github.com/{api.repository}/actions/runs/{record['pending_run_id']})\n"
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a') as output:
            output.write(summary)
    except Exception:
        publish_status(api, sha, 'error', 'Could not verify module approvals; see Details')
        raise


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'refresh'
    if mode not in {'identify', 'refresh'}:
        raise ValueError('Use identify or refresh')
    repository = os.environ['GITHUB_REPOSITORY']
    event = json.loads(Path(os.environ['GITHUB_EVENT_PATH']).read_text())
    if os.environ['GITHUB_EVENT_NAME'] == 'workflow_dispatch':
        if os.environ['GITHUB_REF'] != 'refs/heads/main':
            raise ValueError('Gate refresh must run from main')
        number = int(event['inputs']['pr_number'])
        if number <= 0:
            raise ValueError('Invalid PR number')
    else:
        number = event_pr_number(event['workflow_run'], repository)
    if mode == 'identify':
        with open(os.environ['GITHUB_OUTPUT'], 'a') as output:
            output.write(f'pr_number={number}\n')
        return
    refresh(GitHub(repository, os.environ['GITHUB_TOKEN']), number)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
