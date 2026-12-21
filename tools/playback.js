// Published clips remain playable after the workbench releases the temporary inputs.
const relinkHint = 'The original upload was released. Open this job in TSM Agent, select the original videos and reopen the report to play this segment.';
async function playbackURL(video, clip) {
  if (clip) return clip;
  const local = data.sources[video];
  const job = location.pathname.match(/^(\/api\/jobs\/[a-f0-9]{12})\/files\//);
  if (data.portable || location.protocol === 'file:' || !job) return local;
  if (!local) {
    // An empty source URL marks a temporary upload. It may have been reattached.
    try {
      const status = await fetch(job[1] + '/sources', {cache:'no-store', mode:'same-origin'});
      if (!status.ok || !(await status.json()).sources_available) return '';
    } catch {
      return '';
    }
  }
  return '/api/videos/' + encodeURIComponent(data.videos[video].id) + '/play';
}
